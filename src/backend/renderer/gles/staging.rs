//! Buffers that stay mapped, for big pictures on their way from shared memory to a texture.
//!
//! The driver has buffers of its own for that and frees them soon after. On some GPUs a new one of
//! several megabytes takes longer than a frame, so a window that paints itself after a pause made
//! the compositor miss one. These are only used where the driver was seen to be that slow.

use std::{ptr, time::Duration};

use super::{ffi, version::GlVersion};

/// Smaller pictures are left to the driver.
const BIG: usize = 1024 * 1024;
/// Slower than this is not the copy, it is the driver.
const SLOW: Duration = Duration::from_millis(2);
const SLOW_BYTES_PER_MS: u128 = 2 * 1024 * 1024;
/// Buffers for windows that paint at the same time. With all of them busy the driver does it.
const MOST: usize = 2;

#[derive(Debug)]
struct Kept {
    buffer: ffi::types::GLuint,
    memory: *mut u8,
    size: usize,
    /// Signalled when the GPU has read it, null when it has.
    fence: ffi::types::GLsync,
}

#[derive(Debug)]
pub(super) struct Staging {
    supported: bool,
    slow: bool,
    kept: Vec<Kept>,
}

impl Staging {
    pub(super) fn new(version: GlVersion, extensions: &[String]) -> Self {
        Self {
            supported: version.major >= 3 && extensions.iter().any(|ext| ext == "GL_EXT_buffer_storage"),
            slow: false,
            kept: Vec::new(),
        }
    }

    pub(super) fn wanted(&self, bytes: usize) -> bool {
        self.slow && bytes >= BIG
    }

    /// The driver took `took` for a picture of `bytes`.
    pub(super) fn note(&mut self, bytes: usize, took: Duration) {
        if self.supported && !self.slow && is_slow(bytes, took) {
            tracing::debug!("{bytes} bytes took {took:?} to upload, keeping buffers for that");
            self.slow = true;
        }
    }

    /// Memory for `bytes`, in a buffer that is now bound to `PIXEL_UNPACK_BUFFER`. `None` when
    /// there is none free. [`Self::done`] has to follow.
    ///
    /// # Safety
    /// The context of `gl` is current, always the same one.
    pub(super) unsafe fn start(&mut self, gl: &ffi::Gles2, bytes: usize) -> Option<(usize, *mut u8)> {
        for kept in &mut self.kept {
            if !kept.fence.is_null() && gl.ClientWaitSync(kept.fence, 0, 0) != ffi::TIMEOUT_EXPIRED {
                gl.DeleteSync(kept.fence);
                kept.fence = ptr::null();
            }
        }
        let free = |kept: &Kept| kept.fence.is_null();
        let index = match self.kept.iter().position(|kept| free(kept) && kept.size >= bytes) {
            Some(index) => index,
            None => {
                if self.kept.len() >= MOST {
                    let small = self.kept.iter().position(free)?;
                    gl.DeleteBuffers(1, &self.kept.swap_remove(small).buffer);
                }
                match Kept::new(gl, bytes) {
                    Some(kept) => self.kept.push(kept),
                    None => {
                        self.supported = false;
                        self.slow = false;
                        return None;
                    }
                }
                self.kept.len() - 1
            }
        };
        let kept = &self.kept[index];
        gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, kept.buffer);
        Some((index, kept.memory))
    }

    /// The commands that read buffer `index` were given to `gl`.
    ///
    /// # Safety
    /// As for [`Self::start`].
    pub(super) unsafe fn done(&mut self, gl: &ffi::Gles2, index: usize) {
        self.kept[index].fence = gl.FenceSync(ffi::SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, 0);
    }

    /// # Safety
    /// As for [`Self::start`].
    pub(super) unsafe fn cleanup(&mut self, gl: &ffi::Gles2) {
        for kept in self.kept.drain(..) {
            gl.DeleteSync(kept.fence);
            gl.DeleteBuffers(1, &kept.buffer);
        }
    }
}

impl Kept {
    unsafe fn new(gl: &ffi::Gles2, bytes: usize) -> Option<Self> {
        // Some room, so a window that is made bigger does not need a new one each time.
        let size = bytes.next_multiple_of(4 * BIG);
        let flags = ffi::MAP_WRITE_BIT | ffi::MAP_PERSISTENT_BIT_EXT | ffi::MAP_COHERENT_BIT_EXT;
        let mut buffer = 0;
        gl.GenBuffers(1, &mut buffer);
        gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, buffer);
        gl.BufferStorageEXT(ffi::PIXEL_UNPACK_BUFFER, size as isize, ptr::null(), flags);
        let memory = gl.MapBufferRange(ffi::PIXEL_UNPACK_BUFFER, 0, size as isize, flags);
        gl.BindBuffer(ffi::PIXEL_UNPACK_BUFFER, 0);
        if memory.is_null() {
            gl.DeleteBuffers(1, &buffer);
            return None;
        }
        Some(Self {
            buffer,
            memory: memory.cast(),
            size,
            fence: ptr::null(),
        })
    }
}

fn is_slow(bytes: usize, took: Duration) -> bool {
    bytes >= BIG && took > SLOW && bytes as u128 * 1000 < SLOW_BYTES_PER_MS * took.as_micros()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_slow_driver_gets_kept_buffers() {
        let window = 1920 * 1030 * 4;
        assert!(is_slow(window, Duration::from_micros(6900)));
        assert!(!is_slow(window, Duration::from_micros(800)));
        // A slow machine, but as fast as its memory.
        assert!(!is_slow(4 * window, Duration::from_millis(12)));
        assert!(!is_slow(4000, Duration::from_millis(9)));
    }
}
