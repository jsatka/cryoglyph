use crate::TextArea;
use std::fmt::{self, Display, Formatter};

/// Maximum number of vector glyphs that one effect group can union.
///
/// A deliberately small, deterministic limit keeps the fragment shader's
/// per-pixel work bounded. Callers should retain a fallback for larger groups.
pub const MAX_EFFECT_GLYPHS: usize = 8;

/// Maximum number of shaped glyph candidates examined for one effect prewarm
/// set, and maximum number of unique canonical variants retained by that set.
///
/// This bounds both collection work and the amount of atlas residency that one
/// retained set can protect from eviction.
pub const MAX_EFFECT_PREWARM_GLYPHS: usize = 192;

/// Canonical MTSDF sampling density, in atlas texels per em.
///
/// A glyph generated at this density is reused at every physical font size.
pub const EFFECT_MTSDF_TEXELS_PER_EM: u16 = 64;

/// Supported one-sided MTSDF distance ranges, in canonical atlas texels.
pub const EFFECT_MTSDF_RANGE_TIERS: [u16; 5] = [4, 8, 16, 32, 64];

/// Stable canonical distance class used by MTSDF atlas and warm-set keys.
///
/// The tier depends on effect width/blur relative to the physical font size,
/// but never on glyph origin, subpixel phase, or the absolute font size by
/// itself. A resize therefore reuses an existing entry unless it crosses one
/// of these explicit boundaries.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u16)]
pub enum EffectRangeTier {
    /// Four canonical texels of one-sided distance.
    Texels4 = 4,
    /// Eight canonical texels of one-sided distance.
    Texels8 = 8,
    /// Sixteen canonical texels of one-sided distance.
    Texels16 = 16,
    /// Thirty-two canonical texels of one-sided distance.
    Texels32 = 32,
    /// Sixty-four canonical texels of one-sided distance.
    Texels64 = 64,
}

impl EffectRangeTier {
    /// Supported tiers in ascending order.
    pub const ALL: [Self; 5] = [
        Self::Texels4,
        Self::Texels8,
        Self::Texels16,
        Self::Texels32,
        Self::Texels64,
    ];

    /// One-sided encoded range in canonical atlas texels.
    pub const fn texels(self) -> u16 {
        self as u16
    }

    /// One-sided encoded range in em units.
    pub fn em(self) -> f32 {
        f32::from(self.texels()) / f32::from(EFFECT_MTSDF_TEXELS_PER_EM)
    }

    fn for_required_texels(required: f32) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|tier| f32::from(tier.texels()) >= required)
    }
}

/// Maximum one-sided MTSDF distance range, in canonical atlas texels.
pub const MAX_EFFECT_SPREAD: u16 = 64;

/// Maximum side of one padded glyph MTSDF atlas entry.
pub const MAX_EFFECT_GLYPH_SDF_SIDE: u32 = 2048;

/// Maximum texel count of one padded glyph SDF atlas entry.
///
/// This bounds GPU fragment work before any atlas allocation is committed.
pub const MAX_EFFECT_GLYPH_SDF_PIXELS: u32 = 262_144;

/// Maximum number of flattened outline segments accepted for one glyph.
pub const MAX_EFFECT_GLYPH_SEGMENTS: u32 = 1_024;

/// Maximum texel-by-segment work accepted for one generated glyph.
pub const MAX_EFFECT_GLYPH_WORK: u64 = 16_000_000;

/// Maximum clipped destination area of one union quad.
///
/// Atlas reuse removes generation work from warm resizes, but the fragment
/// shader still samples as many as eight glyphs at every destination pixel.
/// This cap prevents a malformed layout from dispatching a viewport-sized
/// multi-sample workload.
pub const MAX_EFFECT_UNION_PIXELS: u64 = 4_194_304;

/// Default number of new vector glyphs generated in one frame.
pub const DEFAULT_EFFECT_FRAME_GLYPHS: u32 = 2;

/// Default atlas texel generation allowance in one frame.
pub const DEFAULT_EFFECT_FRAME_TEXELS: u64 = 512 * 1_024;

/// Default texel-by-segment generation allowance in one frame.
pub const DEFAULT_EFFECT_FRAME_WORK: u64 = 32 * 1_024 * 1_024;

/// Physical font sizes below this conservative cutoff should use the native
/// whole-group CPU compositor until a platform-specific cutoff is calibrated.
pub const DEFAULT_MTSDF_MIN_PHYSICAL_FONT_SIZE: u16 = 18;

/// Maximum cached missing, empty, transparent, or invalid glyph variants.
pub const MAX_EFFECT_NEGATIVE_GLYPHS: usize = 1024;

const SDF_SAMPLING_PADDING: f32 = 2.0;

/// An outline rendered from a glyph distance field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectOutline {
    /// Straight-alpha RGBA in the render target's color space.
    ///
    /// An iced integration should pass `iced_graphics::color::pack(color)`
    /// components here. The effect shader does not perform another sRGB
    /// conversion.
    pub color: [f32; 4],
    /// Outline width in physical output pixels.
    pub width: f32,
}

/// A shifted, blurred shadow rendered from a glyph distance field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectShadow {
    /// Straight-alpha RGBA in the render target's color space.
    pub color: [f32; 4],
    /// Shadow offset in physical output pixels.
    pub offset: [f32; 2],
    /// Shadow blur radius in physical output pixels.
    pub blur: f32,
}

/// GPU text effects shared by every text area in an [`EffectGroup`].
///
/// All distances are physical output pixels. An iced integration should apply
/// its composed transformation and viewport scale before constructing this
/// value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EffectStyle {
    /// Optional text outline.
    pub outline: Option<EffectOutline>,
    /// Optional text shadow.
    pub shadow: Option<EffectShadow>,
}

impl EffectStyle {
    /// Validates colors, widths, blur, and offsets without applying any
    /// size-dependent range policy.
    pub fn validate(self) -> Result<(), EffectPrepareError> {
        let valid_color = |color: [f32; 4]| color.into_iter().all(f32::is_finite);
        match self.outline {
            Some(outline)
                if outline.width.is_finite()
                    && outline.width >= 0.0
                    && valid_color(outline.color) => {}
            Some(_) => return Err(EffectPrepareError::InvalidEffect),
            None => {}
        }
        match self.shadow {
            Some(shadow)
                if shadow.blur.is_finite()
                    && shadow.blur >= 0.0
                    && shadow.offset[0].is_finite()
                    && shadow.offset[1].is_finite()
                    && valid_color(shadow.color) => {}
            Some(_) => return Err(EffectPrepareError::InvalidEffect),
            None => {}
        }
        Ok(())
    }

    /// Returns the legacy power-of-two physical-pixel SDF spread bucket.
    ///
    /// Production vector preparation must use [`Self::range_tier`] per glyph;
    /// this helper remains only for the physical-SDF reference corpus.
    #[deprecated(note = "use range_tier(physical_font_size) for vector MTSDF effects")]
    pub fn distance_spread(self) -> Result<u16, EffectPrepareError> {
        self.validate()?;

        let normalized = self.normalized();
        let outline = normalized.outline.map_or(0.0, |outline| outline.width);
        let blur = normalized.shadow.map_or(0.0, |shadow| shadow.blur);
        let requested = outline.max(blur).ceil() + SDF_SAMPLING_PADDING;

        if requested > f32::from(u16::MAX) {
            return Err(EffectPrepareError::SpreadTooLarge {
                requested: requested.ceil() as u32,
                max: u16::MAX,
            });
        }

        let requested = requested.max(SDF_SAMPLING_PADDING).ceil() as u32;
        let bucket = requested.next_power_of_two();
        u16::try_from(bucket).map_err(|_| EffectPrepareError::SpreadTooLarge {
            requested,
            max: u16::MAX,
        })
    }

    /// Returns the smallest canonical MTSDF range tier that can represent this
    /// effect at `physical_font_size` without clamping the requested outline
    /// or blur. Shadow offset only changes the effect quad and is deliberately
    /// excluded from the atlas key.
    pub fn distance_range_for_font_size(
        self,
        physical_font_size: f32,
    ) -> Result<u16, EffectPrepareError> {
        self.range_tier(physical_font_size)
            .map(EffectRangeTier::texels)
    }

    /// Returns the stable canonical range class for this effect/font ratio.
    pub fn range_tier(
        self,
        physical_font_size: f32,
    ) -> Result<EffectRangeTier, EffectPrepareError> {
        self.validate()?;
        if !physical_font_size.is_finite() || physical_font_size <= 0.0 {
            return Err(EffectPrepareError::InvalidScale);
        }

        let normalized = self.normalized();
        let outline = normalized.outline.map_or(0.0, |outline| outline.width);
        let blur = normalized.shadow.map_or(0.0, |shadow| shadow.blur);
        let required_em = (outline.max(blur) + SDF_SAMPLING_PADDING) / physical_font_size;
        let required_texels = (required_em * f32::from(EFFECT_MTSDF_TEXELS_PER_EM)).ceil();

        EffectRangeTier::for_required_texels(required_texels).ok_or(
            EffectPrepareError::SpreadTooLarge {
                requested: required_texels.max(0.0) as u32,
                max: MAX_EFFECT_SPREAD,
            },
        )
    }

    pub(crate) fn normalized(self) -> Self {
        Self {
            outline: self
                .outline
                .filter(|outline| outline.width > 0.0 && outline.color[3] > 0.0),
            shadow: self.shadow.filter(|shadow| shadow.color[3] > 0.0),
        }
    }
}

/// Multiple independently positioned text areas rendered as one effect union.
///
/// This supports fixed-slot text where each digit is shaped and anchored by a
/// separate paragraph. The glyph limit applies across all `text_areas`.
pub struct EffectGroup<'a> {
    /// TextArea-compatible physical placement and clipping for each part.
    pub text_areas: Vec<TextArea<'a>>,
    /// Effect shared by every part.
    pub effect: EffectStyle,
    /// Clip-space depth used by the effect quad.
    pub depth: f32,
}

impl<'a> EffectGroup<'a> {
    /// Creates an empty effect group.
    pub fn new(effect: EffectStyle) -> Self {
        Self {
            text_areas: Vec::new(),
            effect,
            depth: 0.0,
        }
    }

    /// Adds one independently placed text area.
    pub fn with_text_area(mut self, text_area: TextArea<'a>) -> Self {
        self.text_areas.push(text_area);
        self
    }

    /// Sets the clip-space depth of the effect quad.
    pub fn with_depth(mut self, depth: f32) -> Self {
        self.depth = depth;
        self
    }
}

/// An error that occurred while preparing GPU text effects.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffectPrepareError {
    /// The device's maximum texture size cannot fit another atlas entry.
    AtlasFull,
    /// One union group contains more vector glyphs than the shader limit.
    TooManyGlyphs {
        /// Number of glyphs observed before preparation stopped.
        glyphs: usize,
        /// Supported maximum.
        max: usize,
    },
    /// One prewarm collection contains too many shaped glyph candidates.
    TooManyPrewarmGlyphs {
        /// Number of candidates observed before collection stopped.
        glyphs: usize,
        /// Supported maximum.
        max: usize,
    },
    /// The derived distance-field spread exceeds the deterministic limit.
    SpreadTooLarge {
        /// Requested range (canonical texels on the vector path).
        requested: u32,
        /// Supported maximum.
        max: u16,
    },
    /// An effect parameter is negative, non-finite, or otherwise invalid.
    InvalidEffect,
    /// A text area has a non-positive or non-finite scale.
    InvalidScale,
    /// Swash returned an image whose byte length does not match its format.
    InvalidGlyphImage,
    /// A padded glyph exceeds the public SDF work caps, the adapter's texture
    /// limit, or another representation/packing bound.
    GlyphTooLarge,
    /// The configured generator rejected an outline or generation request.
    Generator,
}

impl Display for EffectPrepareError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::AtlasFull => formatter.write_str("text-effect SDF atlas is full"),
            Self::TooManyGlyphs { glyphs, max } => {
                write!(
                    formatter,
                    "text-effect group has {glyphs} glyphs; maximum is {max}"
                )
            }
            Self::TooManyPrewarmGlyphs { glyphs, max } => write!(
                formatter,
                "text-effect prewarm collection has {glyphs} glyph candidates; maximum is {max}"
            ),
            Self::SpreadTooLarge { requested, max } => write!(
                formatter,
                "text-effect distance range of {requested} exceeds maximum {max}"
            ),
            Self::InvalidEffect => formatter.write_str("text-effect parameters are invalid"),
            Self::InvalidScale => formatter.write_str("text-effect text area scale is invalid"),
            Self::InvalidGlyphImage => formatter.write_str("Swash returned an invalid glyph image"),
            Self::GlyphTooLarge => formatter.write_str("text-effect glyph is too large"),
            Self::Generator => formatter.write_str("text-effect MTSDF generation failed"),
        }
    }
}

impl std::error::Error for EffectPrepareError {}

/// Rendering backend selected for one prepared effect group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffectBackend {
    /// Size-independent vector MTSDF sampled by the GPU effect shader.
    Mtsdf,
    /// The caller must render its whole-group CPU compositor result.
    CpuFallback,
}

/// Observable reason why a group must stay on the whole-group CPU fallback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffectFallbackReason {
    /// Required canonical glyphs are not resident yet and the frame governor
    /// cannot prepare all of them in this call.
    Pending,
    /// A font contains a color, bitmap, SVG, pixel, or synthetic glyph that
    /// the vector generator cannot represent faithfully.
    UnsupportedGlyph,
    /// The physical size is below the current calibrated MTSDF cutoff.
    TextTooSmall,
    /// The shared per-frame generator budget or per-request miss allowance was
    /// exhausted. Retrying on a later frame may make progress.
    FrameBudgetExceeded,
    /// A single glyph exceeds deterministic segment, texel, or
    /// texel-by-segment complexity caps. Retrying unchanged input will not
    /// help.
    GlyphWorkLimit,
    /// The clipped destination union exceeds the bounded fragment workload.
    OutputAreaLimit,
    /// The bounded MTSDF atlas cannot fit the required warm set.
    AtlasFull,
    /// Input or generator validation failed.
    Invalid,
}

/// All-or-nothing result of preparing an effect batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffectPrepareOutcome {
    /// Every non-empty group is ready for the vector MTSDF render pass.
    Ready {
        /// Backend used by the prepared descriptors.
        backend: EffectBackend,
        /// Number of union groups prepared.
        groups: u32,
        /// Number of glyph descriptors prepared.
        glyphs: u32,
    },
    /// The batch contains no visible effect pixels.
    Empty,
    /// No GPU effect descriptors were retained; the caller must render the
    /// complete group using its CPU fallback.
    Fallback(EffectFallbackReason),
}

impl EffectPrepareOutcome {
    /// Returns the selected backend. Empty batches have no backend.
    pub const fn backend(self) -> Option<EffectBackend> {
        match self {
            Self::Ready { backend, .. } => Some(backend),
            Self::Fallback(_) => Some(EffectBackend::CpuFallback),
            Self::Empty => None,
        }
    }

    /// Returns `true` only when the MTSDF descriptors are ready to render.
    pub const fn is_ready(self) -> bool {
        matches!(self, Self::Ready { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::{EffectPrepareError, EffectRangeTier, EffectShadow, EffectStyle};

    #[test]
    fn canonical_range_has_physical_sampling_padding_and_ignores_offset() {
        let effect = EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0; 4],
                offset: [20.0, -10.0],
                blur: 5.1,
            }),
        };

        assert_eq!(effect.range_tier(64.0), Ok(EffectRangeTier::Texels8));
    }

    #[test]
    fn excessive_spread_is_a_fallback_error() {
        let effect = EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0; 4],
                offset: [0.0; 2],
                blur: 64.0,
            }),
        };

        assert!(matches!(
            effect.range_tier(64.0),
            Err(EffectPrepareError::SpreadTooLarge { .. })
        ));
    }

    #[test]
    fn large_absolute_effect_is_supported_when_its_em_ratio_fits() {
        let effect = EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0; 4],
                offset: [0.0; 2],
                blur: 100.0,
            }),
        };
        assert_eq!(effect.range_tier(512.0), Ok(EffectRangeTier::Texels16));
    }

    #[test]
    fn nearby_effect_widths_share_a_spread_bucket() {
        let effect = |blur| EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0; 4],
                offset: [0.0; 2],
                blur,
            }),
        };

        assert_eq!(effect(4.1).range_tier(64.0), Ok(EffectRangeTier::Texels8));
        assert_eq!(effect(5.9).range_tier(64.0), Ok(EffectRangeTier::Texels8));
    }

    #[test]
    fn non_finite_colors_are_rejected_before_the_shader() {
        let effect = EffectStyle {
            outline: None,
            shadow: Some(EffectShadow {
                color: [1.0, f32::NAN, 1.0, 1.0],
                offset: [0.0; 2],
                blur: 2.0,
            }),
        };

        assert_eq!(
            effect.range_tier(64.0),
            Err(EffectPrepareError::InvalidEffect)
        );
    }

    #[test]
    fn non_contributing_effects_do_not_inflate_spread() {
        let effect = EffectStyle {
            outline: Some(super::EffectOutline {
                color: [1.0; 4],
                width: 0.0,
            }),
            shadow: Some(EffectShadow {
                color: [1.0, 1.0, 1.0, 0.0],
                offset: [1000.0, -1000.0],
                blur: 1000.0,
            }),
        };

        assert_eq!(effect.range_tier(64.0), Ok(EffectRangeTier::Texels4));
        assert_eq!(effect.normalized(), EffectStyle::default());
    }
}
