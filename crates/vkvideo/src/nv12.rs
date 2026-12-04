//! Tightly packed NV12 frames used at the encoder/decoder boundary.

use anyhow::{ensure, Result};

/// A tightly packed 8-bit NV12 (YUV 4:2:0, two-plane) frame.
///
/// Layout is the standard NV12 layout: `width * height` luma bytes followed by
/// `width * height / 2` interleaved U/V bytes. Both dimensions must be even.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nv12Frame {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl Nv12Frame {
    /// Build a frame from tightly packed NV12 bytes.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self> {
        ensure!(width > 0 && height > 0, "NV12 dimensions must be non-zero");
        ensure!(
            width % 2 == 0 && height % 2 == 0,
            "NV12 dimensions must be even (got {width}x{height})"
        );
        let expected = expected_len(width, height)?;
        ensure!(
            data.len() == expected,
            "NV12 data length {} != expected {expected} for {width}x{height}",
            data.len()
        );
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Copy tightly packed NV12 bytes into an owned frame.
    pub fn from_slice(width: u32, height: u32, data: &[u8]) -> Result<Self> {
        Self::new(width, height, data.to_vec())
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Luma plane length in bytes.
    pub fn y_len(&self) -> usize {
        (self.width as usize) * (self.height as usize)
    }

    /// Interleaved chroma plane length in bytes.
    pub fn uv_len(&self) -> usize {
        self.y_len() / 2
    }

    pub fn y_plane(&self) -> &[u8] {
        &self.data[..self.y_len()]
    }

    pub fn uv_plane(&self) -> &[u8] {
        &self.data[self.y_len()..]
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }

    /// A human-readable PSNR over all NV12 bytes. Returns infinity for an
    /// identical frame.
    pub fn psnr(&self, other: &Self) -> f64 {
        assert_eq!(
            (self.width, self.height, self.data.len()),
            (other.width, other.height, other.data.len()),
            "PSNR on differently sized frames"
        );
        let mut se = 0u64;
        for (&a, &b) in self.data.iter().zip(other.data.iter()) {
            let d = a as i32 - b as i32;
            se += (d * d) as u64;
        }
        if se == 0 {
            f64::INFINITY
        } else {
            let mse = se as f64 / self.data.len() as f64;
            10.0 * (255.0f64 * 255.0 / mse).log10()
        }
    }

    /// Mean absolute per-byte difference, useful in tests for a quick sanity
    /// check before looking at PSNR.
    pub fn mean_abs_diff(&self, other: &Self) -> f64 {
        assert_eq!(
            (self.width, self.height, self.data.len()),
            (other.width, other.height, other.data.len()),
            "MAD on differently sized frames"
        );
        let sum: u64 = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs() as u64)
            .sum();
        sum as f64 / self.data.len() as f64
    }
}

fn expected_len(width: u32, height: u32) -> Result<usize> {
    let luma = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| anyhow::anyhow!("NV12 dimensions overflow"))?;
    luma.checked_mul(3)
        .and_then(|n| n.checked_div(2))
        .ok_or_else(|| anyhow::anyhow!("NV12 size overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_and_psnr() {
        let mut data = vec![0u8; 4 * 2 * 3 / 2];
        data[..8].copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
        let f = Nv12Frame::new(4, 2, data.clone()).unwrap();
        assert_eq!(f.y_len(), 8);
        assert_eq!(f.uv_len(), 4);
        assert_eq!(f.y_plane(), &data[..8]);
        assert_eq!(f.uv_plane(), &data[8..]);
        assert!(f.psnr(&f).is_infinite());
        assert_eq!(f.mean_abs_diff(&f), 0.0);

        let mut g = f.clone();
        g.data[0] = 10;
        assert!(f.psnr(&g).is_finite());
        assert!((f.mean_abs_diff(&g) - 10.0 / 12.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_odd_and_wrong_sizes() {
        assert!(Nv12Frame::new(3, 2, vec![0; 9]).is_err());
        assert!(Nv12Frame::new(4, 2, vec![0; 11]).is_err());
        assert!(Nv12Frame::new(0, 2, vec![]).is_err());
    }
}
