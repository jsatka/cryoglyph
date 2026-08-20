use crate::{CacheKey, EffectPrepareError, EffectStyle, MAX_EFFECT_PREWARM_GLYPHS, TextArea};
use cosmic_text::{LayoutGlyph, PhysicalGlyph};

/// A reusable collection of physical glyph variants required by a text effect.
///
/// The stored atlas keys are intentionally opaque: a set can be retained and
/// passed to [`crate::EffectAtlas::ensure_cached`], but it does not expose
/// atlas coordinates that would become stale after growth or eviction.
#[derive(Clone, Debug)]
pub struct EffectCacheSet {
    pub(crate) keys: Vec<EffectGlyphKey>,
}

impl EffectCacheSet {
    /// Collects the unique physical glyph variants used by `text_areas`.
    ///
    /// Position, scale, font size, font weight, subpixel phase, and the
    /// effect's spread bucket all contribute to the same key used by normal
    /// lazy effect preparation. Collection stops with a recoverable error when
    /// either the candidate or unique-key bound is exceeded.
    pub fn from_text_areas<'a>(
        text_areas: impl IntoIterator<Item = TextArea<'a>>,
        effect: EffectStyle,
    ) -> Result<Self, EffectPrepareError> {
        let spread = effect.distance_spread()?;
        if effect.normalized() == EffectStyle::default() {
            return Ok(Self { keys: Vec::new() });
        }

        let mut set = Self { keys: Vec::new() };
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
                    let (_, key) = physical_effect_glyph(
                        glyph,
                        (text_area.left, text_area.top),
                        text_area.scale,
                        spread,
                    );
                    set.insert(key)?;
                }
            }
        }
        Ok(set)
    }

    /// Returns the number of unique physical glyph variants in this set.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` when this set does not require any atlas entries.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    fn insert(&mut self, key: EffectGlyphKey) -> Result<(), EffectPrepareError> {
        if self.keys.contains(&key) {
            return Ok(());
        }
        if self.keys.len() == MAX_EFFECT_PREWARM_GLYPHS {
            return Err(EffectPrepareError::TooManyPrewarmGlyphs {
                glyphs: self.keys.len() + 1,
                max: MAX_EFFECT_PREWARM_GLYPHS,
            });
        }
        self.keys.push(key);
        Ok(())
    }
}

/// Limits the cache-miss work performed by one effect-atlas prewarm call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EffectCacheBudget {
    /// Maximum number of previously unseen glyph variants to rasterize during
    /// this call. A zero budget only touches resident entries and reports the
    /// outstanding work.
    pub max_misses: usize,
}

/// Progress made by one successful effect-atlas prewarm call.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct EffectCacheProgress {
    /// Total unique glyph variants requested by the cache set.
    pub requested: usize,
    /// Variants that are neither positively nor negatively cached after this
    /// call.
    pub remaining: usize,
    /// Previously unseen variants processed during this call. Empty glyphs
    /// count because discovering and negatively caching them consumes the
    /// same Swash lookup budget.
    pub cache_misses_processed: usize,
}

impl EffectCacheProgress {
    /// Returns `true` when every requested variant is positively or
    /// negatively cached.
    pub fn is_complete(self) -> bool {
        self.remaining == 0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct EffectGlyphKey {
    pub(crate) cache_key: CacheKey,
    pub(crate) spread: u16,
}

pub(crate) fn physical_effect_glyph(
    glyph: &LayoutGlyph,
    offset: (f32, f32),
    scale: f32,
    spread: u16,
) -> (PhysicalGlyph, EffectGlyphKey) {
    let physical = glyph.physical(offset, scale);
    let key = EffectGlyphKey {
        cache_key: physical.cache_key,
        spread,
    };
    (physical, key)
}

pub(crate) fn ensure_cached_with<C, E>(
    context: &mut C,
    set: &EffectCacheSet,
    budget: EffectCacheBudget,
    mut touch: impl FnMut(&mut C, EffectGlyphKey) -> Result<bool, E>,
    mut fill: impl FnMut(&mut C, EffectGlyphKey) -> Result<(), E>,
) -> Result<EffectCacheProgress, E> {
    let mut missing = Vec::new();

    // Pass one touches every resident member before any allocation. That
    // protects later members of the set from eviction while earlier misses
    // are filled.
    for &key in &set.keys {
        if !touch(context, key)? {
            missing.push(key);
        }
    }

    let misses_to_process = missing.len().min(budget.max_misses);
    for &key in &missing[..misses_to_process] {
        fill(context, key)?;
    }

    Ok(EffectCacheProgress {
        requested: set.keys.len(),
        remaining: missing.len() - misses_to_process,
        cache_misses_processed: misses_to_process,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        EffectCacheBudget, EffectCacheProgress, EffectCacheSet, EffectGlyphKey, ensure_cached_with,
    };
    use crate::{
        Attrs, Buffer, CacheKey, Color, EffectOutline, EffectPrepareError, EffectStyle, Family,
        FontSystem, LayoutRunIter, MAX_EFFECT_PREWARM_GLYPHS, Metrics, Shaping, TextArea,
        TextBounds, Weight, cosmic_text::CacheKeyFlags, fontdb,
    };

    const INTER_BOLD: &[u8] = include_bytes!("../examples/Inter-Bold.ttf");

    #[test]
    fn collection_uses_exact_physical_keys_and_deduplicates() {
        let mut font_system = deterministic_font_system();
        let buffer = shaped_buffer(&mut font_system, "88", 42.0);
        let effect = EffectStyle {
            outline: Some(EffectOutline {
                color: [1.0; 4],
                width: 3.0,
            }),
            shadow: None,
        };
        let spread = effect.distance_spread().unwrap();
        let area = || TextArea {
            text: buffer.layout_runs(),
            left: 10.125,
            top: 20.375,
            scale: 1.25,
            bounds: TextBounds::default(),
            default_color: Color::rgb(255, 255, 255),
        };

        let set = EffectCacheSet::from_text_areas([area(), area()], effect).unwrap();
        let mut expected = Vec::new();
        for run in buffer.layout_runs() {
            for glyph in run.glyphs {
                let physical = glyph.physical((10.125, 20.375), 1.25);
                let key = EffectGlyphKey {
                    cache_key: physical.cache_key,
                    spread,
                };
                if !expected.contains(&key) {
                    expected.push(key);
                }
            }
        }

        assert!(!set.is_empty());
        assert_eq!(set.len(), expected.len());
        assert_eq!(set.keys, expected);
    }

    #[test]
    fn physical_scale_phase_and_spread_are_part_of_the_key() {
        let mut font_system = deterministic_font_system();
        let buffer = shaped_buffer(&mut font_system, "8", 42.0);
        let collect = |left, scale, width| {
            EffectCacheSet::from_text_areas(
                [TextArea {
                    text: buffer.layout_runs(),
                    left,
                    top: 0.0,
                    scale,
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

        let base = collect(0.125, 1.0, 2.0);
        let different_phase = collect(0.625, 1.0, 2.0);
        let different_scale = collect(0.125, 1.25, 2.0);
        let different_spread = collect(0.125, 1.0, 8.0);

        assert_ne!(base.keys, different_phase.keys);
        assert_ne!(base.keys, different_scale.keys);
        assert_ne!(base.keys, different_spread.keys);
    }

    #[test]
    fn collection_matches_prepare_validation_order() {
        let invalid_area = || TextArea {
            text: LayoutRunIter::from_lines(&[], None, 10.0, 0.0, 0),
            left: 0.0,
            top: 0.0,
            scale: f32::NAN,
            bounds: TextBounds::default(),
            default_color: Color::rgb(255, 255, 255),
        };

        assert!(
            EffectCacheSet::from_text_areas([invalid_area()], EffectStyle::default())
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            EffectCacheSet::from_text_areas(
                [invalid_area()],
                EffectStyle {
                    outline: Some(EffectOutline {
                        color: [1.0; 4],
                        width: 1.0,
                    }),
                    shadow: None,
                }
            )
            .unwrap_err(),
            EffectPrepareError::InvalidScale
        );
        assert_eq!(
            EffectCacheSet::from_text_areas(
                std::iter::empty::<TextArea<'_>>(),
                EffectStyle {
                    outline: Some(EffectOutline {
                        color: [f32::NAN; 4],
                        width: 0.0,
                    }),
                    shadow: None,
                }
            )
            .unwrap_err(),
            EffectPrepareError::InvalidEffect
        );
    }

    #[test]
    fn collection_cap_counts_only_unique_exact_keys() {
        let mut set = EffectCacheSet { keys: Vec::new() };
        for glyph_id in 0..MAX_EFFECT_PREWARM_GLYPHS {
            let key = synthetic_key(glyph_id as u16);
            set.insert(key).unwrap();
            set.insert(key).unwrap();
        }
        assert_eq!(set.len(), MAX_EFFECT_PREWARM_GLYPHS);
        assert_eq!(
            set.insert(synthetic_key(MAX_EFFECT_PREWARM_GLYPHS as u16)),
            Err(EffectPrepareError::TooManyPrewarmGlyphs {
                glyphs: MAX_EFFECT_PREWARM_GLYPHS + 1,
                max: MAX_EFFECT_PREWARM_GLYPHS,
            })
        );
    }

    #[test]
    fn collection_caps_raw_candidates_even_when_keys_repeat() {
        let mut font_system = deterministic_font_system();
        let mut buffer = Buffer::new(&mut font_system, Metrics::new(12.0, 15.0));
        buffer.set_size(Some(100_000.0), Some(100.0));
        buffer.set_text(
            &"8".repeat(MAX_EFFECT_PREWARM_GLYPHS + 1),
            &Attrs::new().family(Family::SansSerif).weight(Weight::BOLD),
            Shaping::Advanced,
            None,
        );
        buffer.shape_until_scroll(&mut font_system, false);
        assert_eq!(
            buffer.layout_runs().flat_map(|run| run.glyphs).count(),
            MAX_EFFECT_PREWARM_GLYPHS + 1
        );

        let error = EffectCacheSet::from_text_areas(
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
                    width: 1.0,
                }),
                shadow: None,
            },
        )
        .unwrap_err();

        assert_eq!(
            error,
            EffectPrepareError::TooManyPrewarmGlyphs {
                glyphs: MAX_EFFECT_PREWARM_GLYPHS + 1,
                max: MAX_EFFECT_PREWARM_GLYPHS,
            }
        );
    }

    #[test]
    fn cache_fill_touches_all_residents_before_budgeted_misses() {
        #[derive(Default)]
        struct Mock {
            resident: Vec<EffectGlyphKey>,
            operations: Vec<(&'static str, EffectGlyphKey)>,
        }

        let keys = (0..4).map(synthetic_key).collect::<Vec<_>>();
        let set = EffectCacheSet { keys: keys.clone() };
        let mut mock = Mock {
            resident: vec![keys[0], keys[2]],
            operations: Vec::new(),
        };
        let progress = ensure_cached_with(
            &mut mock,
            &set,
            EffectCacheBudget { max_misses: 1 },
            |mock, key| {
                mock.operations.push(("touch", key));
                Ok::<_, ()>(mock.resident.contains(&key))
            },
            |mock, key| {
                mock.operations.push(("fill", key));
                mock.resident.push(key);
                Ok::<_, ()>(())
            },
        )
        .unwrap();

        assert_eq!(
            progress,
            EffectCacheProgress {
                requested: 4,
                remaining: 1,
                cache_misses_processed: 1,
            }
        );
        assert_eq!(
            mock.operations,
            vec![
                ("touch", keys[0]),
                ("touch", keys[1]),
                ("touch", keys[2]),
                ("touch", keys[3]),
                ("fill", keys[1]),
            ]
        );
    }

    #[test]
    fn repeated_budgeted_fills_are_deterministic_and_ready_is_noop() {
        #[derive(Default)]
        struct Mock {
            resident: Vec<EffectGlyphKey>,
            builds: u64,
            uploads: u64,
            uploaded_bytes: u64,
        }

        fn ensure(mock: &mut Mock, set: &EffectCacheSet, max_misses: usize) -> EffectCacheProgress {
            ensure_cached_with(
                mock,
                set,
                EffectCacheBudget { max_misses },
                |mock, key| Ok::<_, ()>(mock.resident.contains(&key)),
                |mock, key| {
                    mock.resident.push(key);
                    mock.builds += 1;
                    mock.uploads += 1;
                    mock.uploaded_bytes += 64;
                    Ok::<_, ()>(())
                },
            )
            .unwrap()
        }

        let keys = (0..5).map(synthetic_key).collect::<Vec<_>>();
        let set = EffectCacheSet { keys };
        let mut mock = Mock::default();

        assert_eq!(
            ensure(&mut mock, &set, 0),
            EffectCacheProgress {
                requested: 5,
                remaining: 5,
                cache_misses_processed: 0,
            }
        );
        assert_eq!(ensure(&mut mock, &set, 2).remaining, 3);
        assert_eq!(ensure(&mut mock, &set, 2).remaining, 1);
        assert!(ensure(&mut mock, &set, usize::MAX).is_complete());

        let stats = (mock.builds, mock.uploads, mock.uploaded_bytes);
        assert_eq!(
            ensure(&mut mock, &set, usize::MAX),
            EffectCacheProgress {
                requested: 5,
                remaining: 0,
                cache_misses_processed: 0,
            }
        );
        assert_eq!((mock.builds, mock.uploads, mock.uploaded_bytes), stats);
    }

    #[test]
    fn touch_errors_prevent_all_fill_work() {
        let keys = (0..3).map(synthetic_key).collect::<Vec<_>>();
        let set = EffectCacheSet { keys: keys.clone() };
        let mut operations = Vec::new();
        let result = ensure_cached_with(
            &mut operations,
            &set,
            EffectCacheBudget {
                max_misses: usize::MAX,
            },
            |operations, key| {
                operations.push(("touch", key));
                if key == keys[1] {
                    Err("invalid cached glyph")
                } else {
                    Ok(false)
                }
            },
            |operations, key| {
                operations.push(("fill", key));
                Ok(())
            },
        );

        assert_eq!(result, Err("invalid cached glyph"));
        assert_eq!(operations, vec![("touch", keys[0]), ("touch", keys[1])]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires an explicitly requested native Metal adapter"]
    fn effect_cache_set_survives_real_atlas_growth_trim_and_eviction() {
        use crate::{EffectAtlas, SwashCache};
        use wgpu::{
            Backends, DeviceDescriptor, ErrorFilter, Instance, InstanceDescriptor,
            RequestAdapterOptions, TextureFormat,
        };

        pollster::block_on(async {
            let mut descriptor = InstanceDescriptor::new_without_display_handle();
            descriptor.backends = Backends::METAL;
            let instance = Instance::new(descriptor);
            let adapter = instance
                .request_adapter(&RequestAdapterOptions::default())
                .await
                .expect("the ignored residency test requires a native Metal adapter");
            let (device, queue) = adapter
                .request_device(&DeviceDescriptor::default())
                .await
                .expect("Metal device creation should succeed");
            let validation = device.push_error_scope(ErrorFilter::Validation);

            let mut font_system = deterministic_font_system();
            let buffers: [Buffer; 16] = std::array::from_fn(|index| {
                shaped_buffer(&mut font_system, "8", 72.0 + index as f32 * 0.25)
            });
            let effect = EffectStyle {
                outline: Some(EffectOutline {
                    color: [1.0; 4],
                    width: 3.0,
                }),
                shadow: None,
            };
            let area = |index: usize| TextArea {
                text: buffers[index].layout_runs(),
                left: 0.125,
                top: 0.375,
                scale: 1.0,
                bounds: TextBounds::default(),
                default_color: Color::rgb(255, 255, 255),
            };
            // Interleave two residents with later misses. A one-pass fill can
            // evict the second resident while processing an earlier miss.
            let resident = EffectCacheSet::from_text_areas([area(0), area(8)], effect).unwrap();
            let mixed =
                EffectCacheSet::from_text_areas((0..buffers.len()).map(area), effect).unwrap();
            assert_eq!(resident.len(), 2);
            assert_eq!(mixed.len(), buffers.len());

            let mut atlas =
                EffectAtlas::with_max_size_for_test(&device, TextureFormat::Rgba8Unorm, 512);
            let mut swash_cache = SwashCache::new();
            assert_eq!(
                atlas
                    .ensure_cached(
                        &device,
                        &queue,
                        &mut font_system,
                        &mut swash_cache,
                        &resident,
                        EffectCacheBudget {
                            max_misses: usize::MAX,
                        },
                    )
                    .unwrap()
                    .remaining,
                0
            );

            let base_key = resident.keys[0].cache_key;
            let spread = resident.keys[0].spread;
            let mut reached_full = false;
            for index in 0..512_u32 {
                let phase = ((index % 4) as f32 * 0.25, ((index / 4) % 4) as f32 * 0.25);
                let font_size = 100.0 + (index / 16) as f32 * 0.25;
                let (key, _, _) = CacheKey::new(
                    base_key.font_id,
                    base_key.glyph_id,
                    font_size,
                    phase,
                    base_key.font_weight,
                    base_key.flags,
                );
                match atlas.get_or_insert(
                    &device,
                    &queue,
                    &mut font_system,
                    &mut swash_cache,
                    key,
                    spread,
                ) {
                    Ok(_) => {}
                    Err(EffectPrepareError::AtlasFull) => {
                        reached_full = true;
                        break;
                    }
                    Err(error) => panic!("unexpected filler error: {error}"),
                }
            }
            assert!(
                reached_full,
                "filler corpus must put the capped atlas under pressure"
            );
            assert_eq!(atlas.stats().atlas_size, 512);
            assert!(atlas.stats().texture_generation > 1);

            atlas.trim();
            let before_fill = atlas.stats();
            let expected_misses = mixed.len() - resident.len();
            let progress = atlas
                .ensure_cached(
                    &device,
                    &queue,
                    &mut font_system,
                    &mut swash_cache,
                    &mixed,
                    EffectCacheBudget {
                        max_misses: expected_misses,
                    },
                )
                .unwrap();
            let after_fill = atlas.stats();
            assert_eq!(
                progress,
                EffectCacheProgress {
                    requested: mixed.len(),
                    remaining: 0,
                    cache_misses_processed: expected_misses,
                }
            );
            assert!(
                after_fill.cached_glyphs < before_fill.cached_glyphs + expected_misses,
                "misses should evict unrelated filler entries from the full atlas (before={}, after={}, misses={expected_misses})",
                before_fill.cached_glyphs,
                after_fill.cached_glyphs,
            );

            atlas.trim();
            assert_eq!(
                atlas
                    .ensure_cached(
                        &device,
                        &queue,
                        &mut font_system,
                        &mut swash_cache,
                        &mixed,
                        EffectCacheBudget { max_misses: 0 },
                    )
                    .unwrap(),
                EffectCacheProgress {
                    requested: mixed.len(),
                    remaining: 0,
                    cache_misses_processed: 0,
                }
            );

            let warm_stats = atlas.stats();
            atlas.trim();
            assert_eq!(
                atlas
                    .ensure_cached(
                        &device,
                        &queue,
                        &mut font_system,
                        &mut swash_cache,
                        &mixed,
                        EffectCacheBudget {
                            max_misses: usize::MAX,
                        },
                    )
                    .unwrap()
                    .cache_misses_processed,
                0
            );
            assert_eq!(atlas.stats(), warm_stats);

            let validation_error = validation.pop().await;
            assert!(
                validation_error.is_none(),
                "wgpu validation error: {validation_error:?}"
            );
        });
    }

    fn synthetic_key(glyph_id: u16) -> EffectGlyphKey {
        let (cache_key, _, _) = CacheKey::new(
            fontdb::ID::dummy(),
            glyph_id,
            42.0,
            (0.125, 0.375),
            Weight::NORMAL,
            CacheKeyFlags::empty(),
        );
        EffectGlyphKey {
            cache_key,
            spread: 8,
        }
    }

    fn deterministic_font_system() -> FontSystem {
        let mut database = fontdb::Database::new();
        database.load_font_data(INTER_BOLD.to_vec());
        database.set_sans_serif_family("Inter");
        FontSystem::new_with_locale_and_db("en-US".to_owned(), database)
    }

    fn shaped_buffer(font_system: &mut FontSystem, text: &str, font_size: f32) -> Buffer {
        let mut buffer = Buffer::new(font_system, Metrics::new(font_size, font_size * 1.25));
        buffer.set_size(Some(512.0), Some(128.0));
        buffer.set_text(
            text,
            &Attrs::new().family(Family::SansSerif).weight(Weight::BOLD),
            Shaping::Advanced,
            None,
        );
        buffer.shape_until_scroll(font_system, false);
        buffer
    }
}
