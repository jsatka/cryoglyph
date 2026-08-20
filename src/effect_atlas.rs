use crate::effect_cache::{EffectGlyphKey, ensure_cached_with};
use crate::{
    CacheKey, EffectCacheBudget, EffectCacheProgress, EffectCacheSet, EffectPrepareError,
    FontSystem, MAX_EFFECT_GLYPH_SDF_PIXELS, MAX_EFFECT_GLYPH_SDF_SIDE, MAX_EFFECT_NEGATIVE_GLYPHS,
    SwashCache, SwashContent,
};
use etagere::{AllocId, Allocation, BucketedAtlasAllocator, size2};
use lru::LruCache;
use rustc_hash::FxHasher;
use std::{collections::HashSet, hash::BuildHasherDefault, num::NonZeroUsize, slice};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutEntry,
    BindingResource, BindingType, CommandEncoderDescriptor, Device, Extent3d, Origin3d, Queue,
    ShaderStages, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, TextureViewDimension,
};

type Hasher = BuildHasherDefault<FxHasher>;

#[derive(Clone, Copy, Debug)]
enum NegativeGlyph {
    Empty,
    InvalidImage,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AllocationAction {
    Grow,
    Evict,
    Full,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectGlyphDetails {
    pub atlas_position: [u32; 2],
    pub padded_size: [u32; 2],
    pub image_size: [u32; 2],
    pub top: i32,
    pub left: i32,
    pub spread: u16,
    allocation_id: AllocId,
}

/// Cumulative instrumentation for a physical-size SDF atlas.
///
/// Snapshot two values and subtract counters to distinguish cold atlas misses
/// from warm descriptor-only preparation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectAtlasStats {
    /// Number of SDF glyph variants currently cached.
    pub cached_glyphs: usize,
    /// Number of entries in the bounded negative cache, including invalid
    /// Swash images.
    pub negative_glyphs: usize,
    /// Invalid Swash images within `negative_glyphs`.
    pub invalid_glyphs: usize,
    /// Number of glyph-local SDFs built on the CPU.
    pub sdf_builds: u64,
    /// Number of glyph texture upload calls.
    pub upload_calls: u64,
    /// Total number of glyph SDF bytes uploaded.
    pub uploaded_bytes: u64,
    /// Texture generation, starting at one and incremented on every growth.
    pub texture_generation: u64,
    /// Current square atlas side in texels.
    pub atlas_size: u32,
    /// Number of preparation failures originating in the atlas.
    pub failures: u64,
}

/// A lazy, device-level atlas of physical-size per-glyph signed distance fields.
///
/// This atlas is separate from [`crate::TextAtlas`]; native mask/color glyph
/// caching and rendering are not affected by its lifetime or eviction.
pub struct EffectAtlas {
    texture: Texture,
    texture_view: TextureView,
    pub(crate) bind_group_layout: BindGroupLayout,
    pub(crate) bind_group: BindGroup,
    packer: BucketedAtlasAllocator,
    size: u32,
    max_texture_dimension_2d: u32,
    glyph_cache: LruCache<EffectGlyphKey, EffectGlyphDetails, Hasher>,
    negative_cache: LruCache<EffectGlyphKey, NegativeGlyph, Hasher>,
    glyphs_in_use: HashSet<EffectGlyphKey, Hasher>,
    pub(crate) format: TextureFormat,
    counters: EffectAtlasStats,
}

impl EffectAtlas {
    const INITIAL_SIZE: u32 = 256;
    const MAX_SIZE: u32 = 4096;

    /// Creates an effect atlas for `format`.
    ///
    /// The atlas is capped at 4096² R32Float texels (64 MiB), even when the
    /// adapter exposes a larger texture limit.
    pub fn new(device: &Device, format: TextureFormat) -> Self {
        let max_texture_dimension_2d = device.limits().max_texture_dimension_2d.min(Self::MAX_SIZE);
        let size = Self::INITIAL_SIZE.min(max_texture_dimension_2d);
        let texture = create_texture(device, size);
        let texture_view = texture.create_view(&TextureViewDescriptor::default());
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cryoglyph effect atlas bind group layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    multisampled: false,
                    view_dimension: TextureViewDimension::D2,
                    sample_type: TextureSampleType::Float { filterable: false },
                },
                count: None,
            }],
        });
        let bind_group = create_bind_group(device, &bind_group_layout, &texture_view);

        Self {
            texture,
            texture_view,
            bind_group_layout,
            bind_group,
            packer: BucketedAtlasAllocator::new(size2(size as i32, size as i32)),
            size,
            max_texture_dimension_2d,
            glyph_cache: LruCache::unbounded_with_hasher(Hasher::default()),
            negative_cache: new_negative_cache(),
            glyphs_in_use: HashSet::with_hasher(Hasher::default()),
            format,
            counters: EffectAtlasStats {
                texture_generation: 1,
                atlas_size: size,
                ..EffectAtlasStats::default()
            },
        }
    }

    /// Marks all cached entries as available for LRU eviction in a later frame.
    pub fn trim(&mut self) {
        self.glyphs_in_use.clear();
    }

    /// Returns cumulative cache/build/upload instrumentation.
    pub fn stats(&self) -> EffectAtlasStats {
        let invalid_glyphs = self
            .negative_cache
            .iter()
            .filter(|(_, glyph)| matches!(glyph, NegativeGlyph::InvalidImage))
            .count();
        EffectAtlasStats {
            cached_glyphs: self.glyph_cache.len(),
            negative_glyphs: self.negative_cache.len(),
            invalid_glyphs,
            atlas_size: self.size,
            ..self.counters
        }
    }

    /// Ensures that as much of `set` as `budget` permits is resident.
    ///
    /// Every already-cached set member is touched before the first miss is
    /// rasterized. This keeps requested resident entries protected while new
    /// allocations evict unrelated LRU entries. Empty glyphs are retained in
    /// the bounded negative cache and count as completed work.
    ///
    /// Successful cache work performed before an atlas or glyph error remains
    /// cached. Calling this method again resumes from the keys that are still
    /// missing.
    pub fn ensure_cached(
        &mut self,
        device: &Device,
        queue: &Queue,
        font_system: &mut FontSystem,
        cache: &mut SwashCache,
        set: &EffectCacheSet,
        budget: EffectCacheBudget,
    ) -> Result<EffectCacheProgress, EffectPrepareError> {
        ensure_cached_with(
            self,
            set,
            budget,
            |atlas, key| atlas.touch_cached(key),
            |atlas, key| {
                atlas
                    .get_or_insert(device, queue, font_system, cache, key.cache_key, key.spread)
                    .map(drop)
            },
        )
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn texture_for_test(&self) -> &Texture {
        &self.texture
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn with_max_size_for_test(
        device: &Device,
        format: TextureFormat,
        max_size: u32,
    ) -> Self {
        let mut atlas = Self::new(device, format);
        atlas.max_texture_dimension_2d = max_size
            .clamp(Self::INITIAL_SIZE, atlas.max_texture_dimension_2d)
            .max(atlas.size);
        atlas
    }

    pub(crate) fn get_or_insert(
        &mut self,
        device: &Device,
        queue: &Queue,
        font_system: &mut FontSystem,
        swash_cache: &mut SwashCache,
        cache_key: CacheKey,
        spread: u16,
    ) -> Result<Option<EffectGlyphDetails>, EffectPrepareError> {
        let key = EffectGlyphKey { cache_key, spread };

        if let Some(details) = self.glyph_cache.get(&key).copied() {
            self.glyphs_in_use.insert(key);
            return Ok(Some(details));
        }
        if let Some(negative) = self.negative_cache.get(&key).copied() {
            return match negative {
                NegativeGlyph::Empty => Ok(None),
                NegativeGlyph::InvalidImage => {
                    Err(self.failure(EffectPrepareError::InvalidGlyphImage))
                }
            };
        }

        let Some(image) = swash_cache.get_image_uncached(font_system, cache_key) else {
            self.insert_negative(key, NegativeGlyph::Empty);
            return Ok(None);
        };
        let image_width = image.placement.width;
        let image_height = image.placement.height;
        if image_width == 0 || image_height == 0 {
            self.insert_negative(key, NegativeGlyph::Empty);
            return Ok(None);
        }

        let source_pixels = (image_width as usize)
            .checked_mul(image_height as usize)
            .ok_or_else(|| self.failure(EffectPrepareError::GlyphTooLarge))?;
        let padding = u32::from(spread);
        let padded_width = image_width
            .checked_add(padding.saturating_mul(2))
            .ok_or_else(|| self.failure(EffectPrepareError::GlyphTooLarge))?;
        let padded_height = image_height
            .checked_add(padding.saturating_mul(2))
            .ok_or_else(|| self.failure(EffectPrepareError::GlyphTooLarge))?;
        let Some(padded_pixels) =
            checked_entry_pixels(padded_width, padded_height, self.max_texture_dimension_2d)
        else {
            return Err(self.failure(EffectPrepareError::GlyphTooLarge));
        };

        let Some(alpha) = extract_alpha(image.content, &image.data, source_pixels) else {
            self.insert_negative(key, NegativeGlyph::InvalidImage);
            return Err(self.failure(EffectPrepareError::InvalidGlyphImage));
        };
        if alpha.iter().all(|alpha| *alpha == 0) {
            self.insert_negative(key, NegativeGlyph::Empty);
            return Ok(None);
        }

        let mut padded_alpha = vec![0; padded_pixels];
        for source_y in 0..image_height as usize {
            let source_start = source_y * image_width as usize;
            let target_start =
                (source_y + spread as usize) * padded_width as usize + spread as usize;
            padded_alpha[target_start..target_start + image_width as usize]
                .copy_from_slice(&alpha[source_start..source_start + image_width as usize]);
        }
        let distance =
            signed_distance(&padded_alpha, padded_width as usize, padded_height as usize);
        self.counters.sdf_builds = self.counters.sdf_builds.saturating_add(1);

        let allocation =
            self.allocate(device, queue, padded_width as usize, padded_height as usize)?;
        let atlas_min = allocation.rectangle.min;
        let upload_bytes = padded_pixels
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| self.failure(EffectPrepareError::GlyphTooLarge))?;
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: atlas_min.x as u32,
                    y: atlas_min.y as u32,
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            f32_as_bytes(&distance),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_width * std::mem::size_of::<f32>() as u32),
                rows_per_image: Some(padded_height),
            },
            Extent3d {
                width: padded_width,
                height: padded_height,
                depth_or_array_layers: 1,
            },
        );

        let details = EffectGlyphDetails {
            atlas_position: [atlas_min.x as u32, atlas_min.y as u32],
            padded_size: [padded_width, padded_height],
            image_size: [image_width, image_height],
            top: image.placement.top,
            left: image.placement.left,
            spread,
            allocation_id: allocation.id,
        };
        self.glyph_cache.put(key, details);
        self.glyphs_in_use.insert(key);
        self.counters.upload_calls = self.counters.upload_calls.saturating_add(1);
        self.counters.uploaded_bytes = self
            .counters
            .uploaded_bytes
            .saturating_add(upload_bytes as u64);

        Ok(Some(details))
    }

    fn touch_cached(&mut self, key: EffectGlyphKey) -> Result<bool, EffectPrepareError> {
        if self.glyph_cache.get(&key).is_some() {
            self.glyphs_in_use.insert(key);
            return Ok(true);
        }
        if let Some(negative) = self.negative_cache.get(&key).copied() {
            return match negative {
                NegativeGlyph::Empty => Ok(true),
                NegativeGlyph::InvalidImage => {
                    Err(self.failure(EffectPrepareError::InvalidGlyphImage))
                }
            };
        }
        Ok(false)
    }

    fn allocate(
        &mut self,
        device: &Device,
        queue: &Queue,
        width: usize,
        height: usize,
    ) -> Result<Allocation, EffectPrepareError> {
        loop {
            if let Some(allocation) = self.packer.allocate(size2(width as i32, height as i32)) {
                return Ok(allocation);
            }

            match allocation_action(
                self.size < self.max_texture_dimension_2d,
                self.has_evictable_entry(),
            ) {
                AllocationAction::Grow => {
                    if !self.grow(device, queue) {
                        return Err(self.failure(EffectPrepareError::AtlasFull));
                    }
                }
                AllocationAction::Evict => {
                    debug_assert!(self.evict_one());
                }
                AllocationAction::Full => {
                    return Err(self.failure(EffectPrepareError::AtlasFull));
                }
            }
        }
    }

    fn has_evictable_entry(&self) -> bool {
        self.glyph_cache
            .peek_lru()
            .is_some_and(|(key, _)| !self.glyphs_in_use.contains(key))
    }

    fn evict_one(&mut self) -> bool {
        let Some((&key, _)) = self.glyph_cache.peek_lru() else {
            return false;
        };
        if self.glyphs_in_use.contains(&key) {
            return false;
        }
        let (_, details) = self.glyph_cache.pop_lru().expect("peeked LRU entry");
        self.packer.deallocate(details.allocation_id);
        true
    }

    fn insert_negative(&mut self, key: EffectGlyphKey, glyph: NegativeGlyph) {
        self.negative_cache.put(key, glyph);
    }

    fn grow(&mut self, device: &Device, queue: &Queue) -> bool {
        if self.size >= self.max_texture_dimension_2d {
            return false;
        }

        let new_size = self
            .size
            .saturating_mul(2)
            .min(self.max_texture_dimension_2d);
        let new_texture = create_texture(device, new_size);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cryoglyph effect atlas growth encoder"),
        });
        encoder.copy_texture_to_texture(
            TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            TexelCopyTextureInfo {
                texture: &new_texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            Extent3d {
                width: self.size,
                height: self.size,
                depth_or_array_layers: 1,
            },
        );
        // Submit the copy immediately. `Queue::write_texture` operations made
        // before this point are flushed before the copy, while uploads made
        // after growth are ordered after it. Recording this copy in the
        // caller's not-yet-submitted encoder would let a later queue upload be
        // overwritten by the old-atlas copy at submission time.
        queue.submit([encoder.finish()]);
        self.packer.grow(size2(new_size as i32, new_size as i32));
        self.texture = new_texture;
        self.texture_view = self.texture.create_view(&TextureViewDescriptor::default());
        self.bind_group = create_bind_group(device, &self.bind_group_layout, &self.texture_view);
        self.size = new_size;
        self.counters.texture_generation = self.counters.texture_generation.saturating_add(1);
        self.counters.atlas_size = new_size;
        true
    }

    fn failure(&mut self, error: EffectPrepareError) -> EffectPrepareError {
        self.counters.failures = self.counters.failures.saturating_add(1);
        error
    }
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn glyph_sdf_for_test(
    content: SwashContent,
    data: &[u8],
    image_width: u32,
    image_height: u32,
    spread: u16,
) -> Option<Vec<f32>> {
    let source_pixels = (image_width as usize).checked_mul(image_height as usize)?;
    let alpha = extract_alpha(content, data, source_pixels)?;
    let padding = usize::from(spread);
    let padded_width = image_width as usize + padding * 2;
    let padded_height = image_height as usize + padding * 2;
    let mut padded_alpha = vec![0; padded_width.checked_mul(padded_height)?];
    for source_y in 0..image_height as usize {
        let source_start = source_y * image_width as usize;
        let target_start = (source_y + padding) * padded_width + padding;
        padded_alpha[target_start..target_start + image_width as usize]
            .copy_from_slice(&alpha[source_start..source_start + image_width as usize]);
    }
    Some(signed_distance(&padded_alpha, padded_width, padded_height))
}

fn allocation_action(can_grow: bool, can_evict: bool) -> AllocationAction {
    if can_grow {
        AllocationAction::Grow
    } else if can_evict {
        AllocationAction::Evict
    } else {
        AllocationAction::Full
    }
}

fn new_negative_cache() -> LruCache<EffectGlyphKey, NegativeGlyph, Hasher> {
    LruCache::with_hasher(
        NonZeroUsize::new(MAX_EFFECT_NEGATIVE_GLYPHS).expect("positive negative-cache bound"),
        Hasher::default(),
    )
}

fn checked_entry_pixels(width: u32, height: u32, adapter_max_side: u32) -> Option<usize> {
    let max_side = MAX_EFFECT_GLYPH_SDF_SIDE.min(adapter_max_side);
    if width > max_side || height > max_side {
        return None;
    }
    let pixels = (width as usize).checked_mul(height as usize)?;
    (pixels <= MAX_EFFECT_GLYPH_SDF_PIXELS as usize).then_some(pixels)
}

fn create_texture(device: &Device, size: u32) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some("cryoglyph effect SDF atlas"),
        size: Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::R32Float,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn create_bind_group(device: &Device, layout: &BindGroupLayout, view: &TextureView) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("cryoglyph effect atlas bind group"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(view),
        }],
    })
}

fn extract_alpha(content: SwashContent, data: &[u8], pixels: usize) -> Option<Vec<u8>> {
    match content {
        SwashContent::Mask => (data.len() == pixels).then(|| data.to_vec()),
        SwashContent::Color => (data.len() == pixels.checked_mul(4)?).then(|| {
            data.chunks_exact(4)
                .take(pixels)
                .map(|pixel| pixel[3])
                .collect()
        }),
        SwashContent::SubpixelMask => {
            let channels = if data.len() == pixels.checked_mul(4)? {
                4
            } else if data.len() == pixels.checked_mul(3)? {
                3
            } else {
                return None;
            };
            Some(
                data.chunks_exact(channels)
                    .take(pixels)
                    .map(|pixel| pixel.iter().copied().max().unwrap_or(0))
                    .collect(),
            )
        }
    }
}

fn signed_distance(alpha: &[u8], width: usize, height: usize) -> Vec<f32> {
    debug_assert_eq!(alpha.len(), width * height);
    let max_alpha = alpha.iter().copied().max().unwrap_or(0);
    let alpha_scale = if max_alpha > 0 && max_alpha < 128 {
        255.0 / f32::from(max_alpha)
    } else {
        1.0
    };
    let first_inside_alpha = (0_u16..=u16::from(u8::MAX))
        .find(|alpha| normalized_coverage(*alpha as u8, alpha_scale) >= 0.5)
        .unwrap_or(u16::from(u8::MAX)) as u8;

    let mut distance_to_inside = binary_distance(alpha, width, height, first_inside_alpha, true);
    let distance_to_outside = binary_distance(alpha, width, height, first_inside_alpha, false);

    for (index, distance) in distance_to_inside.iter_mut().enumerate() {
        let coverage = normalized_coverage(alpha[index], alpha_scale);
        if alpha[index] >= first_inside_alpha {
            *distance = 0.5 - distance_to_outside[index].sqrt() + (1.0 - coverage);
        } else {
            *distance = distance.sqrt() - 0.5 - coverage;
        }
    }

    distance_to_inside
}

fn normalized_coverage(alpha: u8, scale: f32) -> f32 {
    (f32::from(alpha) * scale).min(255.0) / 255.0
}

fn binary_distance(
    alpha: &[u8],
    width: usize,
    height: usize,
    first_inside_alpha: u8,
    inside_is_feature: bool,
) -> Vec<f32> {
    let mut output = vec![f32::INFINITY; alpha.len()];
    for (alpha_row, output_row) in alpha
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
    {
        for (alpha, distance) in alpha_row.iter().zip(output_row.iter_mut()) {
            *distance = if (*alpha >= first_inside_alpha) == inside_is_feature {
                0.0
            } else {
                f32::INFINITY
            };
        }
        binary_distance_transform_from_seeds(output_row);
    }

    let mut input_line = vec![f32::INFINITY; height];
    let mut output_line = vec![f32::INFINITY; height];
    let mut sites = Vec::with_capacity(height);
    let mut intersections = Vec::with_capacity(height.saturating_add(1));
    for x in 0..width {
        for y in 0..height {
            input_line[y] = output[y * width + x];
        }
        distance_transform_1d(
            &input_line,
            &mut output_line,
            &mut sites,
            &mut intersections,
        );
        for y in 0..height {
            output[y * width + x] = output_line[y];
        }
    }
    output
}

fn binary_distance_transform_from_seeds(output: &mut [f32]) {
    let mut nearest = None;
    for (index, distance) in output.iter_mut().enumerate() {
        if *distance == 0.0 {
            nearest = Some(index);
        }
        if let Some(site) = nearest {
            let delta = index - site;
            *distance = (delta * delta) as f32;
        }
    }

    nearest = None;
    for index in (0..output.len()).rev() {
        if output[index] == 0.0 {
            nearest = Some(index);
        }
        if let Some(site) = nearest {
            let delta = site - index;
            output[index] = output[index].min((delta * delta) as f32);
        }
    }
}

fn distance_transform_1d(
    input: &[f32],
    output: &mut [f32],
    sites: &mut Vec<usize>,
    intersections: &mut Vec<f64>,
) {
    sites.clear();
    intersections.clear();

    for q in 0..input.len() {
        if !input[q].is_finite() {
            continue;
        }
        if sites.is_empty() {
            sites.push(q);
            intersections.push(f64::NEG_INFINITY);
            intersections.push(f64::INFINITY);
            continue;
        }

        let mut intersection = parabola_intersection(input, q, *sites.last().unwrap());
        while sites.len() > 1 && intersection <= intersections[sites.len() - 1] {
            sites.pop();
            intersections.pop();
            intersection = parabola_intersection(input, q, *sites.last().unwrap());
        }
        let last = intersections.len() - 1;
        intersections[last] = intersection;
        intersections.push(f64::INFINITY);
        sites.push(q);
    }

    if sites.is_empty() {
        output.fill(f32::INFINITY);
        return;
    }

    let mut envelope = 0;
    for (q, distance) in output.iter_mut().enumerate() {
        while intersections[envelope + 1] < q as f64 {
            envelope += 1;
        }
        let site = sites[envelope];
        let delta = q as f64 - site as f64;
        *distance = delta.mul_add(delta, f64::from(input[site])) as f32;
    }
}

fn parabola_intersection(input: &[f32], right: usize, left: usize) -> f64 {
    let right_value = f64::from(input[right]);
    let left_value = f64::from(input[left]);
    let right = right as f64;
    let left = left as f64;
    ((right_value + right * right) - (left_value + left * left)) / (2.0 * (right - left))
}

fn f32_as_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no invalid bit patterns, and this view is bounded by
    // the original slice's exact byte length.
    unsafe { slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

#[cfg(test)]
mod tests {
    use super::{
        AllocationAction, EffectGlyphKey, NegativeGlyph, allocation_action, checked_entry_pixels,
        extract_alpha, new_negative_cache, signed_distance,
    };
    use crate::{
        CacheKey, MAX_EFFECT_GLYPH_SDF_PIXELS, MAX_EFFECT_GLYPH_SDF_SIDE,
        MAX_EFFECT_NEGATIVE_GLYPHS, SwashContent, Weight, cosmic_text::CacheKeyFlags, fontdb,
    };

    #[test]
    fn extracts_each_swash_silhouette_format() {
        assert_eq!(
            extract_alpha(SwashContent::Mask, &[4, 7], 2),
            Some(vec![4, 7])
        );
        assert_eq!(
            extract_alpha(SwashContent::Color, &[1, 2, 3, 4, 5, 6, 7, 8], 2),
            Some(vec![4, 8])
        );
        assert_eq!(
            extract_alpha(SwashContent::SubpixelMask, &[1, 9, 3, 4, 2, 8], 2),
            Some(vec![9, 8])
        );
        assert_eq!(
            extract_alpha(SwashContent::SubpixelMask, &[1, 9, 3, 4, 2, 8, 5, 6], 2),
            Some(vec![9, 8])
        );
        assert_eq!(extract_alpha(SwashContent::Mask, &[4, 7, 9], 2), None);
        assert_eq!(
            extract_alpha(SwashContent::Color, &[1, 2, 3, 4, 5], 1),
            None
        );
    }

    #[test]
    fn signed_distance_is_negative_inside_and_exact_outside() {
        let alpha = [0, 0, 0, 0, 255, 0, 0, 0, 0];
        let distance = signed_distance(&alpha, 3, 3);
        assert!(distance[4] < 0.0);
        assert_eq!(distance[1], 0.5);
        assert!((distance[0] - (2.0_f32.sqrt() - 0.5)).abs() < 0.0001);
    }

    #[test]
    fn fractional_coverage_moves_the_contour_continuously() {
        let distance = signed_distance(&[0, 64, 127, 128, 192, 255, 0], 7, 1);
        assert!(distance[2] > 0.0);
        assert!(distance[3] < 0.0);
        assert!(distance[0] > distance[1]);
    }

    #[test]
    fn cache_key_combines_physical_glyph_and_spread_bucket() {
        let (cache_key, _, _) = CacheKey::new(
            fontdb::ID::dummy(),
            42,
            72.0,
            (10.25, 20.75),
            Weight::NORMAL,
            CacheKeyFlags::empty(),
        );
        let narrow = EffectGlyphKey {
            cache_key,
            spread: 8,
        };
        let same_bucket = EffectGlyphKey {
            cache_key,
            spread: 8,
        };
        let wider_bucket = EffectGlyphKey {
            cache_key,
            spread: 16,
        };

        assert_eq!(narrow, same_bucket);
        assert_ne!(narrow, wider_bucket);
    }

    #[test]
    fn allocation_policy_grows_before_evicting() {
        assert_eq!(allocation_action(true, true), AllocationAction::Grow);
        assert_eq!(allocation_action(true, false), AllocationAction::Grow);
        assert_eq!(allocation_action(false, true), AllocationAction::Evict);
        assert_eq!(allocation_action(false, false), AllocationAction::Full);
    }

    #[test]
    fn entry_work_cap_includes_the_adapter_limit() {
        assert_eq!(
            checked_entry_pixels(
                MAX_EFFECT_GLYPH_SDF_SIDE,
                MAX_EFFECT_GLYPH_SDF_SIDE,
                MAX_EFFECT_GLYPH_SDF_SIDE,
            ),
            Some(MAX_EFFECT_GLYPH_SDF_PIXELS as usize)
        );
        assert_eq!(
            checked_entry_pixels(
                MAX_EFFECT_GLYPH_SDF_SIDE + 1,
                1,
                MAX_EFFECT_GLYPH_SDF_SIDE + 1,
            ),
            None
        );
        assert_eq!(checked_entry_pixels(1024, 1024, 512), None);
    }

    #[test]
    fn negative_cache_has_a_hard_lru_bound() {
        let mut cache = new_negative_cache();
        for glyph_id in 0..=MAX_EFFECT_NEGATIVE_GLYPHS {
            let (cache_key, _, _) = CacheKey::new(
                fontdb::ID::dummy(),
                glyph_id as u16,
                12.0,
                (0.0, 0.0),
                Weight::NORMAL,
                CacheKeyFlags::empty(),
            );
            cache.put(
                EffectGlyphKey {
                    cache_key,
                    spread: 2,
                },
                NegativeGlyph::Empty,
            );
        }

        assert_eq!(cache.len(), MAX_EFFECT_NEGATIVE_GLYPHS);
    }
}
