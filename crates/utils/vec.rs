//! Stack-allocated fixed-capacity `Copy` vector (`InlineVec<T, N>`).
//!
//! Designed for hot game-state structs cloned thousands of times per second inside
//! MCTS trees: cloning copies a single flat contiguous array with zero heap allocations
//! and zero `Drop` overhead.

use std::fmt;
use std::ops::{Deref, DerefMut, Index, IndexMut};

/// Stack-allocated fixed-capacity vector (`Copy` when `T: Copy + Default`, `N <= 255`).
#[derive(Clone, Copy)]
pub struct InlineVec<T: Copy + Default, const N: usize> {
    data: [T; N],
    len: u8,
}

impl<T: Copy + Default, const N: usize> Default for InlineVec<T, N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default, const N: usize> InlineVec<T, N> {
    pub const CAPACITY: usize = N;

    #[inline]
    pub fn new() -> Self {
        Self::new_filled(T::default())
    }

    /// Compile-time (`const fn`) constructor using an explicit default fill value.
    #[inline]
    pub const fn new_filled(fill: T) -> Self {
        const { assert!(N <= u8::MAX as usize, "InlineVec capacity N must be <= 255") };
        Self {
            data: [fill; N],
            len: 0,
        }
    }

    /// Compile-time (`const fn`) slice constructor for static tables in `.rodata`.
    #[inline]
    pub const fn from_slice_filled(src: &[T], fill: T) -> Self {
        const { assert!(N <= u8::MAX as usize, "InlineVec capacity N must be <= 255") };
        assert!(src.len() <= N, "InlineVec capacity exceeded in from_slice_filled");
        let mut data = [fill; N];
        let mut i = 0;
        while i < src.len() {
            data[i] = src[i];
            i += 1;
        }
        Self {
            data,
            len: src.len() as u8,
        }
    }

    #[inline]
    pub fn from_slice(src: &[T]) -> Self {
        assert!(src.len() <= N, "InlineVec capacity {N} exceeded");
        let mut out = Self::new();
        out.data[..src.len()].copy_from_slice(src);
        out.len = src.len() as u8;
        out
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data[..self.len as usize]
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data[..self.len as usize]
    }

    #[inline]
    pub fn push(&mut self, value: T) {
        let idx = self.len as usize;
        assert!(idx < N, "InlineVec capacity {N} exceeded");
        self.data[idx] = value;
        self.len += 1;
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(self.data[self.len as usize])
    }

    #[inline]
    pub fn remove(&mut self, index: usize) -> T {
        let len = self.len as usize;
        assert!(index < len, "InlineVec remove index {index} out of bounds {len}");
        let val = self.data[index];
        for i in index..len - 1 {
            self.data[i] = self.data[i + 1];
        }
        self.len -= 1;
        val
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

impl<T: Copy + Default, const N: usize> Deref for InlineVec<T, N> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Default, const N: usize> DerefMut for InlineVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy + Default, const N: usize> Index<usize> for InlineVec<T, N> {
    type Output = T;
    #[inline]
    fn index(&self, index: usize) -> &T {
        &self.as_slice()[index]
    }
}

impl<T: Copy + Default, const N: usize> IndexMut<usize> for InlineVec<T, N> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.as_mut_slice()[index]
    }
}

impl<T: Copy + Default + PartialEq, const N: usize> PartialEq for InlineVec<T, N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Copy + Default + Eq, const N: usize> Eq for InlineVec<T, N> {}

impl<T: Copy + Default + fmt::Debug, const N: usize> fmt::Debug for InlineVec<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: Copy + Default, const N: usize> FromIterator<T> for InlineVec<T, N> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut out = Self::new();
        for item in iter {
            out.push(item);
        }
        out
    }
}

impl<'a, T: Copy + Default, const N: usize> IntoIterator for &'a InlineVec<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T: Copy + Default, const N: usize> IntoIterator for &'a mut InlineVec<T, N> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_ops_and_copy_semantics() {
        let mut v: InlineVec<u32, 4> = InlineVec::new();
        assert!(v.is_empty());
        v.push(10);
        v.push(20);
        v.push(30);
        assert_eq!(v.as_slice(), &[10, 20, 30]);

        let copy = v; // Copy trait
        assert_eq!(copy, v);

        assert_eq!(v.remove(1), 20);
        assert_eq!(v.as_slice(), &[10, 30]);
        assert_eq!(v.pop(), Some(30));
        assert_eq!(v.pop(), Some(10));
        assert_eq!(v.pop(), None);
        assert_eq!(copy.as_slice(), &[10, 20, 30]);
    }

    #[test]
    #[should_panic(expected = "InlineVec capacity 2 exceeded")]
    fn push_past_capacity_panics() {
        let mut v: InlineVec<u8, 2> = InlineVec::new();
        v.push(1);
        v.push(2);
        v.push(3);
    }
}
