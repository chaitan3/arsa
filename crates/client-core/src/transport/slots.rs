//! Slot memory shared by the native RDMA/TCP path and the TCP frame reader.

use anyhow::{anyhow, Context, Result};

/// Client-side receive slot memory. One contiguous host allocation holds all
/// N slots; RDMA registers each slot range with `ibv_reg_mr`, and the TCP
/// reader writes each frame into its slot region. Keeping the allocation
/// stable lets the Vulkan client import the whole pool once as one
/// host-visible `VkBuffer` (raw/lossless paths).
pub struct ClientSlotMemory {
    ptr: *mut u8,
    len: usize,
    layout: std::alloc::Layout,
    slot_len: usize,
    slot_stride: usize,
    slots: usize,
}

// The pool is shared between the receive path and the TCP video-reader
// thread. Slot ownership is enforced by the reader's free list / recycle
// channel; the allocation itself never moves.
unsafe impl Send for ClientSlotMemory {}
unsafe impl Sync for ClientSlotMemory {}

impl ClientSlotMemory {
    pub fn new(slot_len: usize, slots: usize, headroom: usize) -> Result<Self> {
        anyhow::ensure!(slot_len > 0 && slots > 0, "empty client slot pool");
        let stride = slot_len
            .checked_add(headroom)
            .and_then(|n| n.checked_add(15))
            .map(|n| n & !15)
            .ok_or_else(|| anyhow!("client slot size overflow"))?;
        let used = stride
            .checked_mul(slots)
            .ok_or_else(|| anyhow!("client slot pool size overflow"))?;
        // Page/64K alignment matters for two consumers: ibv_reg_mr and
        // VK_EXT_external_memory_host. A plain Vec is only 16-byte aligned;
        // importing a range whose aligned base is outside the allocation (or
        // smaller than the Vulkan memory-requirements size) makes some
        // drivers, notably Intel, lose the device. Allocate a 64K-aligned,
        // 64K-rounded pool and zero it.
        const ALIGN: usize = 64 * 1024;
        let total = used
            .checked_add(ALIGN - 1)
            .map(|n| n & !(ALIGN - 1))
            .ok_or_else(|| anyhow!("client slot pool size overflow"))?;
        let layout = std::alloc::Layout::from_size_align(total, ALIGN)
            .context("client slot pool layout")?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            anyhow::bail!("allocate {total} byte client slot pool");
        }
        Ok(Self {
            ptr,
            len: total,
            layout,
            slot_len,
            slot_stride: stride,
            slots,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn slot_len(&self) -> usize {
        self.slot_len
    }

    pub fn slot_capacity(&self) -> usize {
        self.slot_stride
    }

    pub fn total_len(&self) -> usize {
        self.len
    }

    pub fn base_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn slot_ptr(&self, slot: usize) -> *mut u8 {
        assert!(slot < self.slots);
        unsafe { self.base_ptr().add(slot * self.slot_stride) }
    }

    pub fn slot(&self, slot: usize) -> &[u8] {
        assert!(slot < self.slots);
        unsafe { std::slice::from_raw_parts(self.slot_ptr(slot), self.slot_len) }
    }

    /// Mutable view for the TCP reader. The caller must own the slot (the
    /// reader's free list), and no other thread may touch it until the frame
    /// is credited back.
    pub unsafe fn slot_mut(&self, slot: usize) -> &mut [u8] {
        assert!(slot < self.slots);
        std::slice::from_raw_parts_mut(self.slot_ptr(slot), self.slot_stride)
    }
}

impl Drop for ClientSlotMemory {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

