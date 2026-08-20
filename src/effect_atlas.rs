use crate::effect_cache::{EffectGlyphKey, EffectGlyphRequest};
use crate::{
    EffectCacheBudget, EffectCacheProgress, EffectCacheSet, EffectFallbackReason,
    EffectPrepareError, EffectRangeTier, EffectWorkBudget, EffectWorkUsage, Font, FontSystem,
    MAX_EFFECT_GLYPH_SDF_PIXELS, MAX_EFFECT_GLYPH_SDF_SIDE, MAX_EFFECT_GLYPH_SEGMENTS,
    MAX_EFFECT_GLYPH_WORK, MAX_EFFECT_NEGATIVE_GLYPHS, Weight, fontdb,
};
use etagere::{AllocId, Allocation, BucketedAtlasAllocator, size2};
use klyff_msdf::{
    GENERATOR_ABI_VERSION, GENERATOR_ALGORITHM_VERSION, GpuAtlasRegion, GpuWriterError,
    MsdfGenerator, MtsdfEncoding, MtsdfGpuWriter, ReadGlyphOutlineError, SkrifaOutlineProvider,
    skrifa::{FontRef, GlyphId},
};
use lru::LruCache;
use rustc_hash::{FxHashMap, FxHasher};
use std::{
    collections::HashSet,
    hash::{BuildHasherDefault, Hasher},
    num::NonZeroUsize,
    sync::{Arc, Mutex, Weak},
};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutEntry,
    BindingResource, BindingType, CommandEncoder, Device, Extent3d, Origin3d, Queue, ShaderStages,
    TexelCopyTextureInfo, Texture, TextureAspect, TextureDescriptor, TextureDimension,
    TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
    TextureViewDimension,
};

type CacheHasher = BuildHasherDefault<FxHasher>;

const ALLOCATION_GUTTER: u32 = 1;
const SAMPLING_PADDING: u32 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NegativeGlyph {
    Empty,
    Fallback(EffectFallbackReason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AllocationAction {
    Grow,
    Evict,
    Full,
}

#[derive(Clone, Debug)]
struct FaceIdentity {
    fingerprint: [u64; 2],
    face_index: u32,
    font: Weak<Font>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectGlyphDetails {
    pub(crate) atlas_position: [u32; 2],
    pub(crate) size: [u32; 2],
    pub(crate) inner_size: [u32; 2],
    pub(crate) padding: [u32; 2],
    pub(crate) min_x_em: f32,
    pub(crate) max_x_em: f32,
    pub(crate) min_y_em: f32,
    pub(crate) max_y_em: f32,
    pub(crate) range_tier: EffectRangeTier,
    allocation_id: AllocId,
}

/// Cumulative instrumentation for the canonical vector MTSDF atlas.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectAtlasStats {
    /// Number of size-independent vector glyph variants currently cached.
    pub cached_glyphs: usize,
    /// Number of entries in the bounded empty/unsupported cache.
    pub negative_glyphs: usize,
    /// Unsupported or invalid vector outlines within `negative_glyphs`.
    pub invalid_glyphs: usize,
    /// Number of glyph-local MTSDFs built on the GPU.
    pub sdf_builds: u64,
    /// Alias documenting that `sdf_builds` are vector MTSDF generations.
    pub mtsdf_builds: u64,
    /// Number of GPU generator batches recorded.
    pub generation_batches: u64,
    /// Total atlas texels shaded by the generator.
    pub generated_texels: u64,
    /// Total texel-by-segment generator work.
    pub generated_work: u64,
    /// Always zero for the vector backend; retained for telemetry source
    /// compatibility with the former CPU-upload atlas.
    pub upload_calls: u64,
    /// Always zero for the vector backend.
    pub uploaded_bytes: u64,
    /// Texture generation, starting at one and incremented on growth.
    pub texture_generation: u64,
    /// Current square atlas side in texels.
    pub atlas_size: u32,
    /// Number of atlas/generator preparation failures.
    pub failures: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub allocation_attempts: u64,
    pub growths: u64,
    /// Active cross-frame/cross-window residency leases.
    pub resident_leases: usize,
    pub fallback_pending: u64,
    pub fallback_unsupported: u64,
    pub fallback_small_text: u64,
    pub fallback_glyph_work: u64,
    pub fallback_output_area: u64,
    pub fallback_atlas_full: u64,
    pub fallback_invalid: u64,
}

#[derive(Default)]
struct ResidencyState {
    atlas_epoch: u64,
    next_id: u64,
    next_generation: u64,
    live: FxHashMap<u64, u64>,
    protected: FxHashMap<EffectGlyphKey, usize>,
}

/// Generation-checked residency protection for a complete warm set.
///
/// A lease is tied to one atlas instance. Dropping an obsolete handle cannot
/// release a newer lease with a recycled ID, and atlas destruction makes the
/// weak handle inert. This allows independent windows to retain overlapping
/// sets without `trim` making another window's glyphs evictable.
pub struct EffectResidencyLease {
    registry: Weak<Mutex<ResidencyState>>,
    id: u64,
    generation: u64,
    atlas_epoch: u64,
    keys: Vec<EffectGlyphKey>,
}

impl std::fmt::Debug for EffectResidencyLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EffectResidencyLease")
            .field("id", &self.id)
            .field("generation", &self.generation)
            .field("atlas_epoch", &self.atlas_epoch)
            .field("glyphs", &self.keys.len())
            .finish()
    }
}

impl EffectResidencyLease {
    /// Opaque generation useful for observable preparation state.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Atlas content epoch captured when this lease was acquired.
    pub const fn atlas_epoch(&self) -> u64 {
        self.atlas_epoch
    }

    /// Number of positive glyph entries protected by this lease.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` for an empty (for example whitespace-only) warm set.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Returns whether the issuing atlas still recognizes this exact lease.
    ///
    /// Font replacement and other atlas-wide identity invalidation advance the
    /// atlas epoch, making prior handles stale even when the device-level atlas
    /// object itself is retained.
    pub fn is_current(&self) -> bool {
        self.registry.upgrade().is_some_and(|registry| {
            registry.lock().is_ok_and(|state| {
                state.atlas_epoch == self.atlas_epoch
                    && state.live.get(&self.id).copied() == Some(self.generation)
            })
        })
    }
}

impl Drop for EffectResidencyLease {
    fn drop(&mut self) {
        let Some(registry) = self.registry.upgrade() else {
            return;
        };
        let Ok(mut state) = registry.lock() else {
            return;
        };
        if state.atlas_epoch != self.atlas_epoch
            || state.live.get(&self.id).copied() != Some(self.generation)
        {
            return;
        }
        state.live.remove(&self.id);
        for key in &self.keys {
            let remove = if let Some(count) = state.protected.get_mut(key) {
                *count = count.saturating_sub(1);
                *count == 0
            } else {
                false
            };
            if remove {
                state.protected.remove(key);
            }
        }
    }
}

struct GenerationJob {
    request: EffectGlyphRequest,
    key: EffectGlyphKey,
    details: EffectGlyphDetails,
    work: EffectWorkUsage,
}

/// A bounded device-level atlas of canonical vector MTSDF glyphs.
///
/// The RGBA8Unorm atlas is independent of native hinted text masks. RGB stores
/// multi-channel pseudo-distance and alpha stores true signed distance. No
/// physical-size bitmap is generated or uploaded on this production path.
pub struct EffectAtlas {
    texture: Texture,
    texture_view: TextureView,
    pub(crate) bind_group_layout: BindGroupLayout,
    pub(crate) bind_group: BindGroup,
    packer: BucketedAtlasAllocator,
    size: u32,
    max_texture_dimension_2d: u32,
    glyph_cache: LruCache<EffectGlyphKey, EffectGlyphDetails, CacheHasher>,
    negative_cache: LruCache<EffectGlyphRequest, NegativeGlyph, CacheHasher>,
    request_keys: FxHashMap<EffectGlyphRequest, EffectGlyphKey>,
    face_identities: FxHashMap<(fontdb::ID, u16), FaceIdentity>,
    glyphs_in_use: HashSet<EffectGlyphKey, CacheHasher>,
    residency: Arc<Mutex<ResidencyState>>,
    generator: MsdfGenerator,
    writer: MtsdfGpuWriter,
    pub(crate) format: TextureFormat,
    counters: EffectAtlasStats,
}

impl EffectAtlas {
    const INITIAL_SIZE: u32 = 256;
    const MAX_SIZE: u32 = 2048;

    /// Creates a 256² RGBA8Unorm MTSDF atlas, capped at 2048² (16 MiB).
    /// `format` remains the destination render-target format used by the
    /// effect pipeline.
    pub fn new(device: &Device, format: TextureFormat) -> Self {
        let max_texture_dimension_2d = device.limits().max_texture_dimension_2d.min(Self::MAX_SIZE);
        let size = Self::INITIAL_SIZE.min(max_texture_dimension_2d);
        let texture = create_texture(device, size);
        let texture_view = texture.create_view(&TextureViewDescriptor::default());
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cryoglyph vector MTSDF atlas bind group layout"),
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

        let mut generator = MsdfGenerator::new();
        // Bound curve flattening error to one quarter of a canonical texel.
        generator
            .set_segment_deviation_threshold(0.25 / f32::from(crate::EFFECT_MTSDF_TEXELS_PER_EM));

        Self {
            texture,
            texture_view,
            bind_group_layout,
            bind_group,
            packer: BucketedAtlasAllocator::new(size2(size as i32, size as i32)),
            size,
            max_texture_dimension_2d,
            glyph_cache: LruCache::unbounded_with_hasher(CacheHasher::default()),
            negative_cache: new_negative_cache(),
            request_keys: FxHashMap::default(),
            face_identities: FxHashMap::default(),
            glyphs_in_use: HashSet::with_hasher(CacheHasher::default()),
            residency: Arc::new(Mutex::new(ResidencyState {
                atlas_epoch: 1,
                ..ResidencyState::default()
            })),
            generator,
            writer: MtsdfGpuWriter::with_limits(
                device,
                klyff_msdf::GenerationLimits {
                    max_segments_per_glyph: MAX_EFFECT_GLYPH_SEGMENTS,
                    max_texels_per_glyph: u64::from(MAX_EFFECT_GLYPH_SDF_PIXELS),
                    max_texel_segment_work: MAX_EFFECT_GLYPH_WORK,
                },
            ),
            format,
            counters: EffectAtlasStats {
                texture_generation: 1,
                atlas_size: size,
                ..EffectAtlasStats::default()
            },
        }
    }

    /// Marks frame-local touches as evictable. Active residency leases remain
    /// protected across this call.
    pub fn trim(&mut self) {
        self.glyphs_in_use.clear();
    }

    /// Returns cumulative cache/generator instrumentation.
    pub fn stats(&self) -> EffectAtlasStats {
        let invalid_glyphs = self
            .negative_cache
            .iter()
            .filter(|(_, glyph)| matches!(glyph, NegativeGlyph::Fallback(_)))
            .count();
        EffectAtlasStats {
            cached_glyphs: self.glyph_cache.len(),
            negative_glyphs: self.negative_cache.len(),
            invalid_glyphs,
            atlas_size: self.size,
            resident_leases: self.residency.lock().map_or(0, |state| state.live.len()),
            ..self.counters
        }
    }

    /// Ensures that as much of `set` as the shared frame budget permits is
    /// resident. GPU generation passes are recorded into `encoder` and are
    /// therefore ordered before the effect sampling pass in the same
    /// submission.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_cached(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        font_system: &mut FontSystem,
        set: &EffectCacheSet,
        request_budget: EffectCacheBudget,
        budget: &mut EffectWorkBudget,
    ) -> Result<EffectCacheProgress, EffectPrepareError> {
        let before = budget.consumed();
        let mut jobs = Vec::new();
        let mut processed = 0_usize;
        let mut misses_attempted = 0_usize;
        let mut stop_reason = None;

        // Touch every resident member before allocating. This preserves an
        // all-or-nothing warm set while unrelated LRU entries are evicted.
        let mut missing = Vec::new();
        for &request in &set.requests {
            match self.request_status(font_system, request)? {
                RequestStatus::Resident => {}
                RequestStatus::Empty => {}
                RequestStatus::Fallback(reason) => {
                    stop_reason.get_or_insert(reason);
                }
                RequestStatus::Missing => missing.push(request),
            }
        }

        for request in missing {
            if misses_attempted >= request_budget.max_misses {
                stop_reason.get_or_insert(EffectFallbackReason::FrameBudgetExceeded);
                break;
            }
            if budget.remaining().glyphs == 0 {
                stop_reason.get_or_insert(EffectFallbackReason::FrameBudgetExceeded);
                break;
            }
            misses_attempted += 1;

            match self.plan_generation(device, encoder, font_system, request, budget) {
                Ok(PlanResult::Job(job)) => {
                    processed += 1;
                    jobs.push(job);
                }
                Ok(PlanResult::Negative(negative)) => {
                    processed += 1;
                    if let NegativeGlyph::Fallback(reason) = negative {
                        stop_reason.get_or_insert(reason);
                    }
                    self.negative_cache.put(request, negative);
                }
                Ok(PlanResult::Deferred(reason)) => {
                    stop_reason.get_or_insert(reason);
                    break;
                }
                Err(error) => {
                    self.rollback_jobs(&jobs);
                    self.writer.clear_pending();
                    return Err(self.failure(error));
                }
            }
        }

        if !jobs.is_empty() {
            if let Err(error) = self.queue_and_write_jobs(device, queue, encoder, &jobs) {
                self.rollback_jobs(&jobs);
                self.writer.clear_pending();
                return Err(self.failure(error));
            }
            let batch_glyphs = jobs.len() as u64;
            let texels = jobs.iter().map(|job| job.work.texels).sum::<u64>();
            let work = jobs
                .iter()
                .map(|job| job.work.texel_segment_work)
                .sum::<u64>();
            for job in jobs {
                self.request_keys.insert(job.request, job.key);
                self.glyph_cache.put(job.key, job.details);
                self.glyphs_in_use.insert(job.key);
            }
            self.counters.sdf_builds = self.counters.sdf_builds.saturating_add(batch_glyphs);
            self.counters.mtsdf_builds = self.counters.mtsdf_builds.saturating_add(batch_glyphs);
            self.counters.generation_batches = self.counters.generation_batches.saturating_add(1);
            self.counters.generated_texels = self.counters.generated_texels.saturating_add(texels);
            self.counters.generated_work = self.counters.generated_work.saturating_add(work);
        }

        let mut resident = 0;
        let mut empty = 0;
        let mut unsupported = 0;
        let mut remaining = 0;
        let mut final_reason = stop_reason;
        for &request in &set.requests {
            match self.request_status(font_system, request)? {
                RequestStatus::Resident => resident += 1,
                RequestStatus::Empty => empty += 1,
                RequestStatus::Fallback(reason) => {
                    unsupported += 1;
                    final_reason.get_or_insert(reason);
                }
                RequestStatus::Missing => remaining += 1,
            }
        }
        if remaining > 0 {
            final_reason.get_or_insert(EffectFallbackReason::Pending);
        }
        if let Some(reason) = final_reason {
            self.observe_fallback(reason);
        }

        let after = budget.consumed();
        let work = usage_difference(after, before);
        Ok(EffectCacheProgress {
            requested: set.len(),
            resident,
            empty,
            unsupported,
            negative: empty + unsupported,
            remaining,
            pending: remaining,
            generated: work.glyphs as usize,
            cache_misses_processed: processed,
            work,
            fallback_reason: final_reason,
        })
    }

    /// Acquires cross-frame/cross-window residency for a complete set.
    /// Returns `None` if any required request is missing or requires fallback.
    pub fn acquire_residency(&mut self, set: &EffectCacheSet) -> Option<EffectResidencyLease> {
        let mut keys = Vec::with_capacity(set.len());
        for request in &set.requests {
            if matches!(
                self.negative_cache.peek(request),
                Some(NegativeGlyph::Empty)
            ) {
                continue;
            }
            let key = *self.request_keys.get(request)?;
            if !self.glyph_cache.contains(&key) {
                return None;
            }
            if !keys.contains(&key) {
                keys.push(key);
            }
        }

        let mut state = self.residency.lock().ok()?;
        state.next_id = state.next_id.wrapping_add(1).max(1);
        state.next_generation = state.next_generation.wrapping_add(1).max(1);
        let id = state.next_id;
        let generation = state.next_generation;
        let atlas_epoch = state.atlas_epoch;
        state.live.insert(id, generation);
        for key in &keys {
            *state.protected.entry(*key).or_default() += 1;
        }
        drop(state);

        Some(EffectResidencyLease {
            registry: Arc::downgrade(&self.residency),
            id,
            generation,
            atlas_epoch,
            keys,
        })
    }

    /// Returns whether `lease` was issued by this atlas instance.
    pub fn owns_lease(&self, lease: &EffectResidencyLease) -> bool {
        lease
            .registry
            .upgrade()
            .is_some_and(|registry| Arc::ptr_eq(&registry, &self.residency) && lease.is_current())
    }

    pub(crate) fn observe_fallback(&mut self, reason: EffectFallbackReason) {
        match reason {
            EffectFallbackReason::Pending | EffectFallbackReason::FrameBudgetExceeded => {
                self.counters.fallback_pending = self.counters.fallback_pending.saturating_add(1);
            }
            EffectFallbackReason::UnsupportedGlyph => {
                self.counters.fallback_unsupported =
                    self.counters.fallback_unsupported.saturating_add(1);
            }
            EffectFallbackReason::TextTooSmall => {
                self.counters.fallback_small_text =
                    self.counters.fallback_small_text.saturating_add(1);
            }
            EffectFallbackReason::GlyphWorkLimit => {
                self.counters.fallback_glyph_work =
                    self.counters.fallback_glyph_work.saturating_add(1);
            }
            EffectFallbackReason::OutputAreaLimit => {
                self.counters.fallback_output_area =
                    self.counters.fallback_output_area.saturating_add(1);
            }
            EffectFallbackReason::AtlasFull => {
                self.counters.fallback_atlas_full =
                    self.counters.fallback_atlas_full.saturating_add(1);
            }
            EffectFallbackReason::Invalid => {
                self.counters.fallback_invalid = self.counters.fallback_invalid.saturating_add(1);
            }
        }
    }

    pub(crate) fn details(
        &mut self,
        request: EffectGlyphRequest,
    ) -> Result<Option<EffectGlyphDetails>, EffectFallbackReason> {
        if let Some(negative) = self.negative_cache.get(&request).copied() {
            return match negative {
                NegativeGlyph::Empty => Ok(None),
                NegativeGlyph::Fallback(reason) => Err(reason),
            };
        }
        let Some(key) = self.request_keys.get(&request).copied() else {
            return Err(EffectFallbackReason::Pending);
        };
        let Some(details) = self.glyph_cache.get(&key).copied() else {
            return Err(EffectFallbackReason::Pending);
        };
        self.glyphs_in_use.insert(key);
        Ok(Some(details))
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn texture_for_test(&self) -> &Texture {
        &self.texture
    }

    fn request_status(
        &mut self,
        font_system: &mut FontSystem,
        request: EffectGlyphRequest,
    ) -> Result<RequestStatus, EffectPrepareError> {
        // Resolve first so a FontSystem reload that reuses a fontdb ID clears
        // stale positive aliases and negative classifications.
        let (key, _, _) = match self.resolve_face(font_system, request) {
            Ok(resolved) => resolved,
            Err(_) => {
                let reason = EffectFallbackReason::Invalid;
                self.negative_cache
                    .put(request, NegativeGlyph::Fallback(reason));
                return Ok(RequestStatus::Fallback(reason));
            }
        };
        if let Some(negative) = self.negative_cache.get(&request).copied() {
            return Ok(match negative {
                NegativeGlyph::Empty => RequestStatus::Empty,
                NegativeGlyph::Fallback(reason) => RequestStatus::Fallback(reason),
            });
        }
        self.request_keys.insert(request, key);
        if self.glyph_cache.get(&key).is_some() {
            self.counters.cache_hits = self.counters.cache_hits.saturating_add(1);
            self.glyphs_in_use.insert(key);
            Ok(RequestStatus::Resident)
        } else {
            self.counters.cache_misses = self.counters.cache_misses.saturating_add(1);
            Ok(RequestStatus::Missing)
        }
    }

    #[allow(clippy::drop_non_drop)] // Explicitly ends GlyphOutline's generator borrow before growth.
    fn plan_generation(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        font_system: &mut FontSystem,
        request: EffectGlyphRequest,
        budget: &mut EffectWorkBudget,
    ) -> Result<PlanResult, EffectPrepareError> {
        if request.synthetic_flags != 0 {
            return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                EffectFallbackReason::UnsupportedGlyph,
            )));
        }

        let (key, font, face_index) = self.resolve_face(font_system, request)?;
        let Ok(font_ref) = FontRef::from_index(font.data(), face_index) else {
            return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                EffectFallbackReason::Invalid,
            )));
        };
        let provider = SkrifaOutlineProvider::with_weight(
            font_ref,
            GlyphId::new(u32::from(request.glyph_id)),
            f32::from(request.weight),
        );
        let outline = match self.generator.read_glyph(&provider) {
            Ok(outline) => outline,
            Err(ReadGlyphOutlineError::EmptyGlyph) => {
                return Ok(PlanResult::Negative(NegativeGlyph::Empty));
            }
            Err(ReadGlyphOutlineError::ShouldRasterize | ReadGlyphOutlineError::NotFound) => {
                return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                    EffectFallbackReason::UnsupportedGlyph,
                )));
            }
            Err(ReadGlyphOutlineError::Other(_)) => {
                return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                    EffectFallbackReason::Invalid,
                )));
            }
        };

        let inner_width = match canonical_inner_side(outline.width_em()) {
            Ok(side) => side,
            Err(_) => {
                return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                    EffectFallbackReason::GlyphWorkLimit,
                )));
            }
        };
        let inner_height = match canonical_inner_side(outline.height_em()) {
            Ok(side) => side,
            Err(_) => {
                return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                    EffectFallbackReason::GlyphWorkLimit,
                )));
            }
        };
        // `inner_*` rounds each outline bound up independently. Consequently,
        // one atlas texel is not necessarily exactly 1/64 em (most visibly for
        // narrow glyphs such as `:`). Derive padding from the actual axis
        // texel size so the generated plane always reaches the advertised
        // canonical distance range. The final two texels are reserved for
        // bounded bilinear sampling at the allocation edge.
        let padding_x =
            match canonical_axis_padding(outline.width_em(), inner_width, request.range_tier) {
                Ok(padding) => padding,
                Err(_) => {
                    return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                        EffectFallbackReason::GlyphWorkLimit,
                    )));
                }
            };
        let padding_y =
            match canonical_axis_padding(outline.height_em(), inner_height, request.range_tier) {
                Ok(padding) => padding,
                Err(_) => {
                    return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                        EffectFallbackReason::GlyphWorkLimit,
                    )));
                }
            };
        let width = inner_width
            .checked_add(padding_x.saturating_mul(2))
            .ok_or(EffectPrepareError::GlyphTooLarge)?;
        let height = inner_height
            .checked_add(padding_y.saturating_mul(2))
            .ok_or(EffectPrepareError::GlyphTooLarge)?;
        let allocation_width = width
            .checked_add(ALLOCATION_GUTTER.saturating_mul(2))
            .ok_or(EffectPrepareError::GlyphTooLarge)?;
        let allocation_height = height
            .checked_add(ALLOCATION_GUTTER.saturating_mul(2))
            .ok_or(EffectPrepareError::GlyphTooLarge)?;
        if checked_entry_pixels(width, height, self.max_texture_dimension_2d).is_none() {
            return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                EffectFallbackReason::GlyphWorkLimit,
            )));
        }

        let encoding = encoding(request.range_tier)?;
        let estimate = match self.writer.estimate_glyph(
            &outline,
            GpuAtlasRegion {
                layer: 0,
                min_x: 0,
                min_y: 0,
                width,
                height,
                padding_x,
                padding_y,
            },
            encoding,
        ) {
            Ok(estimate) => estimate,
            Err(
                GpuWriterError::TooManySegments { .. }
                | GpuWriterError::TooManyTexels { .. }
                | GpuWriterError::TooMuchWork { .. },
            ) => {
                return Ok(PlanResult::Negative(NegativeGlyph::Fallback(
                    EffectFallbackReason::GlyphWorkLimit,
                )));
            }
            Err(_) => return Err(EffectPrepareError::Generator),
        };
        let usage = EffectWorkUsage {
            glyphs: 1,
            texels: estimate.texels,
            texel_segment_work: estimate.texel_segment_work,
        };
        if !budget.can_consume(usage) {
            return Ok(PlanResult::Deferred(
                EffectFallbackReason::FrameBudgetExceeded,
            ));
        }

        let min_x_em = outline.min_x_em();
        let max_x_em = outline.max_x_em();
        let min_y_em = outline.min_y_em();
        let max_y_em = outline.max_y_em();

        // The common path allocates while the first processed outline is
        // still borrowed and queues it immediately, avoiding a second outline
        // extraction/overlap-cleanup pass. Only an atlas grow/eviction boundary
        // needs to drop and recreate the outline.
        self.counters.allocation_attempts = self.counters.allocation_attempts.saturating_add(1);
        let immediate_allocation = self
            .packer
            .allocate(size2(allocation_width as i32, allocation_height as i32));
        let allocation = match immediate_allocation {
            Some(allocation) => {
                let region =
                    region_for_allocation(allocation, width, height, [padding_x, padding_y]);
                if self.writer.add_glyph(outline, region, encoding).is_err() {
                    self.packer.deallocate(allocation.id);
                    return Err(EffectPrepareError::Generator);
                }
                allocation
            }
            None => {
                drop(outline);
                let allocation =
                    match self.allocate(device, encoder, allocation_width, allocation_height) {
                        Ok(allocation) => allocation,
                        Err(EffectPrepareError::AtlasFull) => {
                            return Ok(PlanResult::Deferred(EffectFallbackReason::AtlasFull));
                        }
                        Err(error) => return Err(error),
                    };
                let font_ref = FontRef::from_index(font.data(), face_index)
                    .map_err(|_| EffectPrepareError::Generator)?;
                let provider = SkrifaOutlineProvider::with_weight(
                    font_ref,
                    GlyphId::new(u32::from(request.glyph_id)),
                    f32::from(request.weight),
                );
                let outline = self
                    .generator
                    .read_glyph(&provider)
                    .map_err(|_| EffectPrepareError::Generator)?;
                let region =
                    region_for_allocation(allocation, width, height, [padding_x, padding_y]);
                if self.writer.add_glyph(outline, region, encoding).is_err() {
                    self.packer.deallocate(allocation.id);
                    return Err(EffectPrepareError::Generator);
                }
                allocation
            }
        };
        let consumed = budget.consume(usage);
        debug_assert!(consumed);
        let atlas_min = allocation.rectangle.min;
        let atlas_position = [
            atlas_min.x as u32 + ALLOCATION_GUTTER,
            atlas_min.y as u32 + ALLOCATION_GUTTER,
        ];
        Ok(PlanResult::Job(GenerationJob {
            request,
            key,
            details: EffectGlyphDetails {
                atlas_position,
                size: [width, height],
                inner_size: [inner_width, inner_height],
                padding: [padding_x, padding_y],
                min_x_em,
                max_x_em,
                min_y_em,
                max_y_em,
                range_tier: request.range_tier,
                allocation_id: allocation.id,
            },
            work: usage,
        }))
    }

    fn queue_and_write_jobs(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        jobs: &[GenerationJob],
    ) -> Result<(), EffectPrepareError> {
        debug_assert!(!jobs.is_empty());
        self.writer
            .write_glyphs(device, queue, encoder, &self.texture)
            .map(|_| ())
            .map_err(|_| EffectPrepareError::Generator)
    }

    fn resolve_face(
        &mut self,
        font_system: &mut FontSystem,
        request: EffectGlyphRequest,
    ) -> Result<(EffectGlyphKey, Arc<Font>, u32), EffectPrepareError> {
        let face_index = font_system
            .db()
            .face(request.font_id)
            .map(|face| face.index)
            .ok_or(EffectPrepareError::Generator)?;
        let font = font_system
            .get_font(request.font_id, Weight(request.weight))
            .ok_or(EffectPrepareError::Generator)?;
        let face_key = (request.font_id, request.weight);
        let identity_matches = self.face_identities.get(&face_key).map(|identity| {
            identity.face_index == face_index
                && identity
                    .font
                    .upgrade()
                    .is_some_and(|known| Arc::ptr_eq(&known, &font))
        });
        if identity_matches == Some(false) {
            let changed_font_id = request.font_id;
            self.request_keys
                .retain(|cached, _| cached.font_id != changed_font_id);
            let stale_negative = self
                .negative_cache
                .iter()
                .filter_map(|(cached, _)| (cached.font_id == request.font_id).then_some(*cached))
                .collect::<Vec<_>>();
            for cached in stale_negative {
                self.negative_cache.pop(&cached);
            }
            if let Ok(mut residency) = self.residency.lock() {
                residency.atlas_epoch = residency.atlas_epoch.wrapping_add(1).max(1);
                residency.live.clear();
                residency.protected.clear();
            }
        }
        if identity_matches != Some(true) {
            self.face_identities.insert(
                face_key,
                FaceIdentity {
                    fingerprint: face_fingerprint(font.data(), face_index),
                    face_index,
                    font: Arc::downgrade(&font),
                },
            );
        }
        let identity = self
            .face_identities
            .get(&face_key)
            .expect("inserted face identity");
        let key = EffectGlyphKey {
            face_fingerprint: identity.fingerprint,
            face_index: identity.face_index,
            glyph_id: request.glyph_id,
            weight_coordinate: request.weight,
            synthetic_flags: request.synthetic_flags,
            generator_abi: GENERATOR_ABI_VERSION,
            generator_algorithm: GENERATOR_ALGORITHM_VERSION,
            resolution: crate::EFFECT_MTSDF_TEXELS_PER_EM,
            range_tier: request.range_tier,
        };
        Ok((key, font, face_index))
    }

    fn allocate(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        width: u32,
        height: u32,
    ) -> Result<Allocation, EffectPrepareError> {
        loop {
            self.counters.allocation_attempts = self.counters.allocation_attempts.saturating_add(1);
            if let Some(allocation) = self.packer.allocate(size2(width as i32, height as i32)) {
                return Ok(allocation);
            }
            match allocation_action(
                self.size < self.max_texture_dimension_2d,
                self.has_evictable_entry(),
            ) {
                AllocationAction::Grow => {
                    if !self.grow(device, encoder) {
                        return Err(EffectPrepareError::AtlasFull);
                    }
                }
                AllocationAction::Evict => {
                    debug_assert!(self.evict_one());
                }
                AllocationAction::Full => return Err(EffectPrepareError::AtlasFull),
            }
        }
    }

    fn has_evictable_entry(&self) -> bool {
        has_evictable_key(&self.glyph_cache, |key| self.is_protected(key))
    }

    fn is_protected(&self, key: &EffectGlyphKey) -> bool {
        self.glyphs_in_use.contains(key)
            || self
                .residency
                .lock()
                .is_ok_and(|state| state.protected.contains_key(key))
    }

    fn evict_one(&mut self) -> bool {
        // LRU's oldest entry may be leased while a newer one is not. Walk in
        // LRU order and promote protected entries until an evictable one is
        // found, bounded by the current cache size.
        for _ in 0..self.glyph_cache.len() {
            let Some((&key, _)) = self.glyph_cache.peek_lru() else {
                return false;
            };
            if self.is_protected(&key) {
                let _ = self.glyph_cache.get(&key);
                continue;
            }
            let (_, details) = self.glyph_cache.pop_lru().expect("peeked LRU entry");
            self.packer.deallocate(details.allocation_id);
            self.request_keys.retain(|_, cached_key| *cached_key != key);
            self.counters.evictions = self.counters.evictions.saturating_add(1);
            return true;
        }
        false
    }

    fn grow(&mut self, device: &Device, encoder: &mut CommandEncoder) -> bool {
        if self.size >= self.max_texture_dimension_2d {
            return false;
        }
        let new_size = self
            .size
            .saturating_mul(2)
            .min(self.max_texture_dimension_2d);
        let new_texture = create_texture(device, new_size);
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
        self.packer.grow(size2(new_size as i32, new_size as i32));
        self.texture = new_texture;
        self.texture_view = self.texture.create_view(&TextureViewDescriptor::default());
        self.bind_group = create_bind_group(device, &self.bind_group_layout, &self.texture_view);
        self.size = new_size;
        self.counters.texture_generation = self.counters.texture_generation.saturating_add(1);
        self.counters.growths = self.counters.growths.saturating_add(1);
        self.counters.atlas_size = new_size;
        true
    }

    fn rollback_jobs(&mut self, jobs: &[GenerationJob]) {
        for job in jobs {
            self.packer.deallocate(job.details.allocation_id);
        }
    }

    fn failure(&mut self, error: EffectPrepareError) -> EffectPrepareError {
        self.counters.failures = self.counters.failures.saturating_add(1);
        error
    }
}

#[derive(Clone, Copy, Debug)]
enum RequestStatus {
    Resident,
    Empty,
    Fallback(EffectFallbackReason),
    Missing,
}

enum PlanResult {
    Job(GenerationJob),
    Negative(NegativeGlyph),
    Deferred(EffectFallbackReason),
}

fn usage_difference(after: EffectWorkUsage, before: EffectWorkUsage) -> EffectWorkUsage {
    EffectWorkUsage {
        glyphs: after.glyphs.saturating_sub(before.glyphs),
        texels: after.texels.saturating_sub(before.texels),
        texel_segment_work: after
            .texel_segment_work
            .saturating_sub(before.texel_segment_work),
    }
}

fn region_for_allocation(
    allocation: Allocation,
    width: u32,
    height: u32,
    padding: [u32; 2],
) -> GpuAtlasRegion {
    GpuAtlasRegion {
        layer: 0,
        min_x: allocation.rectangle.min.x as u32 + ALLOCATION_GUTTER,
        min_y: allocation.rectangle.min.y as u32 + ALLOCATION_GUTTER,
        width,
        height,
        padding_x: padding[0],
        padding_y: padding[1],
    }
}

fn encoding(tier: EffectRangeTier) -> Result<MtsdfEncoding, EffectPrepareError> {
    MtsdfEncoding::canonical(u32::from(tier.texels())).map_err(|_| EffectPrepareError::Generator)
}

fn canonical_inner_side(size_em: f32) -> Result<u32, EffectPrepareError> {
    if !size_em.is_finite() || size_em < 0.0 {
        return Err(EffectPrepareError::Generator);
    }
    let side = (size_em * f32::from(crate::EFFECT_MTSDF_TEXELS_PER_EM))
        .ceil()
        .max(1.0);
    if side > MAX_EFFECT_GLYPH_SDF_SIDE as f32 {
        return Err(EffectPrepareError::GlyphTooLarge);
    }
    Ok(side as u32)
}

fn canonical_axis_padding(
    size_em: f32,
    inner_side: u32,
    tier: EffectRangeTier,
) -> Result<u32, EffectPrepareError> {
    if !size_em.is_finite() || size_em <= 0.0 || inner_side == 0 {
        return Err(EffectPrepareError::Generator);
    }

    let texel_em = size_em / inner_side as f32;
    let encoded = (tier.em() / texel_em).ceil();
    if !texel_em.is_finite()
        || texel_em <= 0.0
        || !encoded.is_finite()
        || encoded > (MAX_EFFECT_GLYPH_SDF_SIDE - SAMPLING_PADDING) as f32
    {
        return Err(EffectPrepareError::GlyphTooLarge);
    }

    Ok(encoded as u32 + SAMPLING_PADDING)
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

fn has_evictable_key<T>(
    cache: &LruCache<EffectGlyphKey, T, CacheHasher>,
    mut is_protected: impl FnMut(&EffectGlyphKey) -> bool,
) -> bool {
    cache.iter().any(|(key, _)| !is_protected(key))
}

fn new_negative_cache() -> LruCache<EffectGlyphRequest, NegativeGlyph, CacheHasher> {
    LruCache::with_hasher(
        NonZeroUsize::new(MAX_EFFECT_NEGATIVE_GLYPHS).expect("positive negative-cache bound"),
        CacheHasher::default(),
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

fn face_fingerprint(data: &[u8], face_index: u32) -> [u64; 2] {
    let mut forward = FxHasher::default();
    forward.write_u32(face_index);
    forward.write(data);
    let mut reverse = FxHasher::default();
    reverse.write_u64(0x4d54_5344_462d_7631);
    reverse.write_u32(face_index);
    for chunk in data.rchunks(64) {
        reverse.write(chunk);
    }
    [forward.finish(), reverse.finish()]
}

fn create_texture(device: &Device, size: u32) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some("cryoglyph vector MTSDF effect atlas"),
        size: Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING
            | TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_DST
            | TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn create_bind_group(device: &Device, layout: &BindGroupLayout, view: &TextureView) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("cryoglyph vector MTSDF effect atlas bind group"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(view),
        }],
    })
}

#[cfg(test)]
mod tests {
    use super::{
        AllocationAction, EffectGlyphKey, EffectGlyphRequest, EffectRangeTier, NegativeGlyph,
        ResidencyState, allocation_action, canonical_axis_padding, canonical_inner_side,
        checked_entry_pixels, face_fingerprint, has_evictable_key, new_negative_cache,
    };
    use crate::{
        EffectFallbackReason, MAX_EFFECT_GLYPH_SDF_PIXELS, MAX_EFFECT_GLYPH_SDF_SIDE,
        MAX_EFFECT_NEGATIVE_GLYPHS, fontdb,
    };
    use std::sync::{Arc, Mutex};

    fn request(glyph_id: u16) -> EffectGlyphRequest {
        EffectGlyphRequest {
            font_id: fontdb::ID::dummy(),
            glyph_id,
            weight: 400,
            synthetic_flags: 0,
            range_tier: EffectRangeTier::Texels8,
        }
    }

    #[test]
    fn face_fingerprint_includes_bytes_and_collection_index() {
        assert_ne!(
            face_fingerprint(b"font-a", 0),
            face_fingerprint(b"font-b", 0)
        );
        assert_ne!(
            face_fingerprint(b"font-a", 0),
            face_fingerprint(b"font-a", 1)
        );
        assert_eq!(
            face_fingerprint(b"font-a", 0),
            face_fingerprint(b"font-a", 0)
        );
    }

    #[test]
    fn canonical_key_has_no_physical_size_or_origin_fields() {
        let key = EffectGlyphKey {
            face_fingerprint: [1, 2],
            face_index: 0,
            glyph_id: 42,
            weight_coordinate: 700,
            synthetic_flags: 0,
            generator_abi: 1,
            generator_algorithm: 2,
            resolution: 64,
            range_tier: EffectRangeTier::Texels16,
        };
        let moved_and_resized = key;
        assert_eq!(key, moved_and_resized);
    }

    #[test]
    fn allocation_policy_grows_before_evicting() {
        assert_eq!(allocation_action(true, true), AllocationAction::Grow);
        assert_eq!(allocation_action(true, false), AllocationAction::Grow);
        assert_eq!(allocation_action(false, true), AllocationAction::Evict);
        assert_eq!(allocation_action(false, false), AllocationAction::Full);
    }

    #[test]
    fn protected_oldest_does_not_hide_newer_evictable_entry() {
        let oldest = key(1);
        let newer = key(2);
        let mut cache = lru::LruCache::unbounded_with_hasher(super::CacheHasher::default());
        cache.put(oldest, ());
        cache.put(newer, ());
        assert_eq!(cache.peek_lru().map(|(key, _)| *key), Some(oldest));
        assert!(has_evictable_key(&cache, |candidate| *candidate == oldest));
    }

    #[test]
    fn entry_work_cap_includes_adapter_limit() {
        assert_eq!(
            checked_entry_pixels(512, 512, MAX_EFFECT_GLYPH_SDF_SIDE),
            Some(MAX_EFFECT_GLYPH_SDF_PIXELS as usize)
        );
        assert_eq!(
            checked_entry_pixels(513, 512, MAX_EFFECT_GLYPH_SDF_SIDE),
            None
        );
        assert_eq!(checked_entry_pixels(256, 256, 128), None);
    }

    #[test]
    fn axis_padding_covers_the_canonical_range_after_inner_rounding() {
        let size_em = 0.1;
        let inner = canonical_inner_side(size_em).unwrap();
        assert_eq!(inner, 7);

        let padding = canonical_axis_padding(size_em, inner, EffectRangeTier::Texels8).unwrap();
        assert_eq!(padding, 11);

        let generated_range_em =
            (padding - super::SAMPLING_PADDING) as f32 * size_em / inner as f32;
        assert!(generated_range_em >= EffectRangeTier::Texels8.em());
    }

    #[test]
    fn canonical_axis_padding_stays_exact_for_integral_texel_bounds() {
        let size_em = 0.5;
        let inner = canonical_inner_side(size_em).unwrap();
        assert_eq!(inner, 32);
        assert_eq!(
            canonical_axis_padding(size_em, inner, EffectRangeTier::Texels8),
            Ok(10)
        );
    }

    #[test]
    fn negative_cache_has_a_hard_lru_bound() {
        let mut cache = new_negative_cache();
        for glyph_id in 0..=MAX_EFFECT_NEGATIVE_GLYPHS {
            cache.put(
                request(glyph_id as u16),
                NegativeGlyph::Fallback(EffectFallbackReason::UnsupportedGlyph),
            );
        }
        assert_eq!(cache.len(), MAX_EFFECT_NEGATIVE_GLYPHS);
    }

    #[test]
    fn stale_generation_cannot_release_a_newer_lease_record() {
        let state = Arc::new(Mutex::new(ResidencyState::default()));
        let key = key(1);
        {
            let mut locked = state.lock().unwrap();
            locked.live.insert(7, 2);
            locked.protected.insert(key, 1);
        }
        let stale = super::EffectResidencyLease {
            registry: Arc::downgrade(&state),
            id: 7,
            generation: 1,
            atlas_epoch: 0,
            keys: vec![key],
        };
        assert!(!stale.is_current());
        drop(stale);
        let locked = state.lock().unwrap();
        assert_eq!(locked.live.get(&7), Some(&2));
        assert_eq!(locked.protected.get(&key), Some(&1));
    }

    #[test]
    fn atlas_epoch_invalidation_is_observable_from_the_lease() {
        let state = Arc::new(Mutex::new(ResidencyState::default()));
        let lease = super::EffectResidencyLease {
            registry: Arc::downgrade(&state),
            id: 4,
            generation: 9,
            atlas_epoch: 0,
            keys: Vec::new(),
        };
        state.lock().unwrap().live.insert(4, 9);
        assert!(lease.is_current());

        state.lock().unwrap().atlas_epoch = 1;
        assert!(!lease.is_current());
    }

    fn key(glyph_id: u16) -> EffectGlyphKey {
        EffectGlyphKey {
            face_fingerprint: [1, 2],
            face_index: 0,
            glyph_id,
            weight_coordinate: 400,
            synthetic_flags: 0,
            generator_abi: 1,
            generator_algorithm: 2,
            resolution: 64,
            range_tier: EffectRangeTier::Texels8,
        }
    }
}
