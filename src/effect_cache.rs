use crate::{
    EffectFallbackReason, EffectPrepareError, EffectRangeTier, EffectStyle, LayoutGlyph,
    MAX_EFFECT_PREWARM_GLYPHS, TextArea, cosmic_text::CacheKeyFlags, fontdb,
};

/// A reusable collection of canonical vector glyph variants required by a
/// text effect.
///
/// Unlike a physical raster cache, the identity deliberately excludes font
/// size, output scale, glyph position, subpixel phase, clip bounds, and effect
/// color. A change in size only changes this set when the effect/font ratio
/// crosses an [`EffectRangeTier`] boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EffectCacheSet {
    pub(crate) requests: Vec<EffectGlyphRequest>,
}

impl EffectCacheSet {
    pub(crate) fn from_requests(
        requests: impl IntoIterator<Item = EffectGlyphRequest>,
    ) -> Result<Self, EffectPrepareError> {
        let mut set = Self {
            requests: Vec::new(),
        };
        for request in requests {
            set.insert(request)?;
        }
        Ok(set)
    }

    /// Collects the unique canonical vector glyph variants used by
    /// `text_areas`.
    pub fn from_text_areas<'a>(
        text_areas: impl IntoIterator<Item = TextArea<'a>>,
        effect: EffectStyle,
    ) -> Result<Self, EffectPrepareError> {
        // Preserve the useful property that a disabled effect does not care
        // about otherwise invalid text placement.
        effect.validate()?;
        if effect.normalized() == EffectStyle::default() {
            return Ok(Self {
                requests: Vec::new(),
            });
        }

        let mut set = Self {
            requests: Vec::new(),
        };
        let mut candidates = 0_usize;
        for text_area in text_areas {
            if !text_area.scale.is_finite() || text_area.scale <= 0.0 {
                return Err(EffectPrepareError::InvalidScale);
            }

            for run in text_area.text {
                for glyph in run.glyphs {
                    candidates += 1;
                    if candidates > MAX_EFFECT_PREWARM_GLYPHS {
                        return Err(EffectPrepareError::TooManyPrewarmGlyphs {
                            glyphs: candidates,
                            max: MAX_EFFECT_PREWARM_GLYPHS,
                        });
                    }
                    set.insert(effect_glyph_request(glyph, text_area.scale, effect)?)?;
                }
            }
        }
        Ok(set)
    }

    /// Number of unique canonical variants in the set.
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// Returns `true` when this set does not require any atlas entries.
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// Iterates the canonical distance tiers represented in this warm set.
    pub fn range_tiers(&self) -> impl Iterator<Item = EffectRangeTier> + '_ {
        self.requests.iter().map(|request| request.range_tier)
    }

    fn insert(&mut self, request: EffectGlyphRequest) -> Result<(), EffectPrepareError> {
        if self.requests.contains(&request) {
            return Ok(());
        }
        if self.requests.len() == MAX_EFFECT_PREWARM_GLYPHS {
            return Err(EffectPrepareError::TooManyPrewarmGlyphs {
                glyphs: self.requests.len() + 1,
                max: MAX_EFFECT_PREWARM_GLYPHS,
            });
        }
        self.requests.push(request);
        Ok(())
    }
}

/// Per-frame MTSDF generation governor shared by visible preparation and
/// required/speculative prewarming.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EffectWorkBudget {
    remaining_glyphs: u32,
    remaining_texels: u64,
    remaining_work: u64,
    consumed: EffectWorkUsage,
}

impl EffectWorkBudget {
    /// Creates a fresh budget with the supplied hard limits.
    pub const fn new(max_new_glyphs: u32, max_texels: u64, max_work: u64) -> Self {
        Self {
            remaining_glyphs: max_new_glyphs,
            remaining_texels: max_texels,
            remaining_work: max_work,
            consumed: EffectWorkUsage::ZERO,
        }
    }

    /// Recommended production budget: two new glyphs, 512k generated texels,
    /// and 32M texel-by-segment operations per frame.
    pub const fn standard_frame() -> Self {
        Self::new(
            crate::DEFAULT_EFFECT_FRAME_GLYPHS,
            crate::DEFAULT_EFFECT_FRAME_TEXELS,
            crate::DEFAULT_EFFECT_FRAME_WORK,
        )
    }

    /// Remaining allowance.
    pub const fn remaining(self) -> EffectWorkUsage {
        EffectWorkUsage {
            glyphs: self.remaining_glyphs,
            texels: self.remaining_texels,
            texel_segment_work: self.remaining_work,
        }
    }

    /// Work already charged to this budget.
    pub const fn consumed(self) -> EffectWorkUsage {
        self.consumed
    }

    pub(crate) fn can_consume(self, usage: EffectWorkUsage) -> bool {
        usage.glyphs <= self.remaining_glyphs
            && usage.texels <= self.remaining_texels
            && usage.texel_segment_work <= self.remaining_work
    }

    pub(crate) fn consume(&mut self, usage: EffectWorkUsage) -> bool {
        if !self.can_consume(usage) {
            return false;
        }
        self.remaining_glyphs -= usage.glyphs;
        self.remaining_texels -= usage.texels;
        self.remaining_work -= usage.texel_segment_work;
        self.consumed.glyphs = self.consumed.glyphs.saturating_add(usage.glyphs);
        self.consumed.texels = self.consumed.texels.saturating_add(usage.texels);
        self.consumed.texel_segment_work = self
            .consumed
            .texel_segment_work
            .saturating_add(usage.texel_segment_work);
        true
    }
}

impl Default for EffectWorkBudget {
    fn default() -> Self {
        Self::standard_frame()
    }
}

/// Accounted generator work.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectWorkUsage {
    /// Newly generated glyphs.
    pub glyphs: u32,
    /// Atlas texels shaded by the generator.
    pub texels: u64,
    /// Texels multiplied by flattened outline segments.
    pub texel_segment_work: u64,
}

impl EffectWorkUsage {
    pub(crate) const ZERO: Self = Self {
        glyphs: 0,
        texels: 0,
        texel_segment_work: 0,
    };
}

/// Backward-compatible miss-count budget used by older integrations.
/// New code should share one [`EffectWorkBudget`] across all frame work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EffectCacheBudget {
    /// Maximum number of new glyphs to attempt.
    pub max_misses: usize,
}

impl From<EffectCacheBudget> for EffectWorkBudget {
    fn from(value: EffectCacheBudget) -> Self {
        Self::new(
            u32::try_from(value.max_misses).unwrap_or(u32::MAX),
            u64::MAX,
            u64::MAX,
        )
    }
}

/// Observable progress of one prewarm call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectCacheProgress {
    /// Total unique canonical variants requested.
    pub requested: usize,
    /// Positive atlas entries resident after this call.
    pub resident: usize,
    /// Empty variants known after this call. These count as complete and do
    /// not require fallback.
    pub empty: usize,
    /// Unsupported/invalid variants known after this call. Any non-zero value
    /// requires the whole-group CPU fallback.
    pub unsupported: usize,
    /// Compatibility total of `empty + unsupported`.
    pub negative: usize,
    /// Variants that still require generator work.
    pub remaining: usize,
    /// Compatibility alias for `remaining` with explicit warm-state wording.
    pub pending: usize,
    /// Newly generated variants in this call.
    pub generated: usize,
    /// Compatibility alias for `generated` plus newly classified negatives.
    pub cache_misses_processed: usize,
    /// Generator work charged to the shared frame budget.
    pub work: EffectWorkUsage,
    /// Why the set is incomplete, if observable at this point.
    pub fallback_reason: Option<EffectFallbackReason>,
}

impl EffectCacheProgress {
    /// Returns `true` when every requested variant has a stable positive or
    /// negative classification.
    pub fn is_complete(self) -> bool {
        self.remaining == 0
    }

    /// Returns `true` when every requested variant is a renderable resident
    /// vector entry (empty glyphs do not count against readiness).
    pub fn is_ready(self) -> bool {
        self.remaining == 0 && self.fallback_reason.is_none()
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct EffectGlyphRequest {
    pub(crate) font_id: fontdb::ID,
    pub(crate) glyph_id: u16,
    pub(crate) weight: u16,
    pub(crate) synthetic_flags: u32,
    pub(crate) range_tier: EffectRangeTier,
}

/// Content-addressed identity used by the resident atlas.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct EffectGlyphKey {
    pub(crate) face_fingerprint: [u64; 2],
    pub(crate) face_index: u32,
    pub(crate) glyph_id: u16,
    pub(crate) weight_coordinate: u16,
    pub(crate) synthetic_flags: u32,
    pub(crate) generator_abi: u32,
    pub(crate) generator_algorithm: u32,
    pub(crate) resolution: u16,
    pub(crate) range_tier: EffectRangeTier,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EffectGlyphPlacement {
    pub(crate) request: EffectGlyphRequest,
    pub(crate) font_size: f32,
    pub(crate) pen_x: f32,
    pub(crate) baseline_y: f32,
}

pub(crate) fn effect_glyph_request(
    glyph: &LayoutGlyph,
    scale: f32,
    effect: EffectStyle,
) -> Result<EffectGlyphRequest, EffectPrepareError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(EffectPrepareError::InvalidScale);
    }
    let physical_font_size = glyph.font_size * scale;
    if !physical_font_size.is_finite() || physical_font_size <= 0.0 {
        return Err(EffectPrepareError::InvalidScale);
    }
    let synthetic = CacheKeyFlags::FAKE_ITALIC | CacheKeyFlags::PIXEL_FONT;
    Ok(EffectGlyphRequest {
        font_id: glyph.font_id,
        glyph_id: glyph.glyph_id,
        weight: glyph.font_weight.0,
        synthetic_flags: (glyph.cache_key_flags & synthetic).bits(),
        range_tier: effect.range_tier(physical_font_size)?,
    })
}

pub(crate) fn effect_glyph_placement(
    glyph: &LayoutGlyph,
    offset: (f32, f32),
    scale: f32,
    line_y: f32,
    effect: EffectStyle,
) -> Result<EffectGlyphPlacement, EffectPrepareError> {
    let request = effect_glyph_request(glyph, scale, effect)?;
    let physical = glyph.physical(offset, scale);
    Ok(EffectGlyphPlacement {
        request,
        font_size: glyph.font_size * scale,
        pen_x: physical.x as f32 + physical.cache_key.x_bin.as_float(),
        baseline_y: (line_y * scale).round()
            + physical.y as f32
            + physical.cache_key.y_bin.as_float(),
    })
}

#[cfg(test)]
mod tests {
    use super::{EffectCacheSet, EffectWorkBudget, EffectWorkUsage};
    use crate::{
        Attrs, Buffer, Color, EffectOutline, EffectStyle, Family, FontSystem, Metrics, Shaping,
        TextArea, TextBounds, Weight, fontdb,
    };

    const INTER_BOLD: &[u8] = include_bytes!("../examples/Inter-Bold.ttf");

    #[test]
    fn canonical_set_reuses_size_position_and_subpixel_changes_within_a_tier() {
        let mut font_system = deterministic_font_system();
        let small = shaped_buffer(&mut font_system, "88", 40.0);
        let large = shaped_buffer(&mut font_system, "88", 44.0);
        let effect = EffectStyle {
            outline: Some(EffectOutline {
                color: [1.0; 4],
                width: 2.0,
            }),
            shadow: None,
        };
        let base = EffectCacheSet::from_text_areas([area(&small, 10.125, 1.0)], effect).unwrap();
        let moved = EffectCacheSet::from_text_areas([area(&small, 10.625, 1.0)], effect).unwrap();
        let resized = EffectCacheSet::from_text_areas([area(&large, 10.125, 1.0)], effect).unwrap();

        assert_eq!(base, moved);
        assert_eq!(base, resized);
        assert_eq!(base.len(), 1);
    }

    #[test]
    fn crossing_a_range_boundary_changes_the_warm_identity() {
        let mut font_system = deterministic_font_system();
        let buffer = shaped_buffer(&mut font_system, "8", 64.0);
        let collect = |width| {
            EffectCacheSet::from_text_areas(
                [TextArea {
                    text: buffer.layout_runs(),
                    left: 0.0,
                    top: 0.0,
                    scale: 1.0,
                    bounds: TextBounds::default(),
                    default_color: Color::rgb(255, 255, 255),
                }],
                EffectStyle {
                    outline: Some(EffectOutline {
                        color: [1.0; 4],
                        width,
                    }),
                    shadow: None,
                },
            )
            .unwrap()
        };

        assert_ne!(collect(2.0), collect(7.0));
    }

    #[test]
    fn shared_work_budget_is_accountable() {
        let mut budget = EffectWorkBudget::new(2, 100, 1_000);
        let first = EffectWorkUsage {
            glyphs: 1,
            texels: 40,
            texel_segment_work: 300,
        };
        assert!(budget.consume(first));
        assert!(!budget.consume(EffectWorkUsage {
            glyphs: 2,
            texels: 1,
            texel_segment_work: 1,
        }));
        assert_eq!(budget.consumed(), first);
        assert_eq!(budget.remaining().glyphs, 1);
    }

    fn deterministic_font_system() -> FontSystem {
        let mut db = fontdb::Database::new();
        db.load_font_data(INTER_BOLD.to_vec());
        db.set_sans_serif_family("Inter");
        FontSystem::new_with_locale_and_db("en-US".to_owned(), db)
    }

    fn shaped_buffer(font_system: &mut FontSystem, text: &str, size: f32) -> Buffer {
        let mut buffer = Buffer::new(font_system, Metrics::new(size, size * 1.2));
        buffer.set_size(Some(1_000.0), Some(200.0));
        buffer.set_text(
            text,
            &Attrs::new().family(Family::SansSerif).weight(Weight::BOLD),
            Shaping::Advanced,
            None,
        );
        buffer.shape_until_scroll(font_system, false);
        buffer
    }

    fn area(buffer: &Buffer, left: f32, scale: f32) -> TextArea<'_> {
        TextArea {
            text: buffer.layout_runs(),
            left,
            top: 20.375,
            scale,
            bounds: TextBounds::default(),
            default_color: Color::rgb(255, 255, 255),
        }
    }
}
