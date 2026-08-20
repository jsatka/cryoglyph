use crate::{
    Attrs, Buffer as TextBuffer, Cache, Color, EffectAtlas, EffectCacheBudget, EffectCacheSet,
    EffectGroup, EffectOutline, EffectPrepareOutcome, EffectRenderer, EffectShadow, EffectStyle,
    EffectWorkBudget, Family, FontSystem, Metrics, Resolution, Shaping, SwashCache, TextArea,
    TextBounds, Viewport, Weight, fontdb,
};
use std::sync::mpsc;
use wgpu::{
    AdapterInfo, Backends, BufferDescriptor, BufferUsages, COPY_BYTES_PER_ROW_ALIGNMENT,
    CommandEncoderDescriptor, DeviceDescriptor, ErrorFilter, Extent3d, Instance,
    InstanceDescriptor, LoadOp, MapMode, MultisampleState, Operations, Origin3d, PollType,
    RenderPassColorAttachment, RenderPassDescriptor, RequestAdapterOptions, StoreOp,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};

const INTER_BOLD: &[u8] = include_bytes!("../../examples/Inter-Bold.ttf");
const WIDTH: u32 = 384;
const HEIGHT: u32 = 160;
const CELL: i32 = 128;

#[test]
#[ignore = "requires an explicitly requested native Metal adapter"]
fn effect_gpu_metal_corpus() {
    // Opt in with:
    // cargo test --lib effect_gpu_metal_corpus -- --ignored --nocapture
    pollster::block_on(async {
        let (device, queue, adapter_info) = metal_device().await;
        let validation = device.push_error_scope(ErrorFilter::Validation);
        let cache = Cache::new(&device);
        let mut viewport = Viewport::new(&device, &cache);
        viewport.update(
            &queue,
            Resolution {
                width: WIDTH,
                height: HEIGHT,
            },
        );
        let mut font_system = deterministic_font_system();
        let small = shaped_buffer(&mut font_system, "8", 48.0);
        let large = shaped_buffer(&mut font_system, "8", 96.0);
        let effect_small = effect(4.0);
        let effect_large = effect(8.0);
        assert_eq!(
            effect_small.range_tier(48.0).unwrap(),
            effect_large.range_tier(96.0).unwrap(),
            "the corpus pair must share a canonical range tier",
        );

        let mut atlas = EffectAtlas::new(&device, TextureFormat::Rgba8Unorm);
        let mut renderer = EffectRenderer::new(&atlas, &device, MultisampleState::default(), None);
        let mut swash_cache = SwashCache::new();

        let mut cold_encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cryoglyph cold MTSDF corpus encoder"),
        });
        let mut cold_budget = generous_budget();
        let cold = renderer
            .prepare_group(
                &device,
                &queue,
                &mut cold_encoder,
                &mut font_system,
                &mut atlas,
                &viewport,
                [area(&small, 28.125, 34.375, TextBounds::default())],
                effect_small,
                &mut swash_cache,
                &mut cold_budget,
            )
            .expect("cold MTSDF preparation");
        assert!(matches!(
            cold,
            EffectPrepareOutcome::Ready { glyphs: 1, .. }
        ));
        queue.submit([cold_encoder.finish()]);
        device.poll(PollType::wait_indefinitely()).unwrap();
        let cold_stats = atlas.stats();
        assert_eq!(cold_stats.mtsdf_builds, 1);
        assert_eq!(cold_stats.upload_calls, 0);

        // Same face/glyph/weight/range at twice the physical size must be a
        // descriptor-only cache hit, with no MTSDF regeneration or upload.
        let mut warm_encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cryoglyph cross-size warm corpus encoder"),
        });
        let mut warm_budget = generous_budget();
        let warm = renderer
            .prepare_group(
                &device,
                &queue,
                &mut warm_encoder,
                &mut font_system,
                &mut atlas,
                &viewport,
                [area(&large, 24.625, 18.125, TextBounds::default())],
                effect_large,
                &mut swash_cache,
                &mut warm_budget,
            )
            .expect("warm cross-size MTSDF preparation");
        assert!(warm.is_ready());
        queue.submit([warm_encoder.finish()]);
        device.poll(PollType::wait_indefinitely()).unwrap();
        let warm_stats = atlas.stats();
        assert_eq!(warm_stats.mtsdf_builds, cold_stats.mtsdf_builds);
        assert_eq!(warm_stats.upload_calls, 0);
        assert!(warm_stats.cache_hits > cold_stats.cache_hits);

        // Read the generated asset itself: RGB median and alpha true-distance
        // must both span outside (<0.5) and inside (>0.5) encodings.
        let atlas_size = warm_stats.atlas_size;
        let (atlas_bytes, atlas_stride) = read_texture(
            &device,
            &queue,
            atlas.texture_for_test(),
            atlas_size,
            atlas_size,
            4,
        );
        let glyph = renderer.glyphs.first().expect("one prepared glyph");
        assert_mtsdf_semantics(&atlas_bytes, atlas_stride, glyph);

        // Single glyph and exact duplicate union must be byte-identical. A
        // third cell verifies strict per-area clipping.
        let clip = TextBounds {
            left: 2 * CELL + 42,
            top: 46,
            right: 2 * CELL + 92,
            bottom: 116,
        };
        let groups = vec![
            EffectGroup {
                text_areas: vec![area(&small, 24.125, 34.375, TextBounds::default())],
                effect: effect_small,
                depth: 0.0,
            },
            EffectGroup {
                text_areas: vec![
                    area(&small, CELL as f32 + 24.125, 34.375, TextBounds::default()),
                    area(&small, CELL as f32 + 24.125, 34.375, TextBounds::default()),
                ],
                effect: effect_small,
                depth: 0.0,
            },
            EffectGroup {
                text_areas: vec![area(&small, (2 * CELL) as f32 + 24.125, 34.375, clip)],
                effect: effect_small,
                depth: 0.0,
            },
        ];
        let output = output_texture(&device);
        let view = output.create_view(&TextureViewDescriptor::default());
        let mut render_encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cryoglyph union/clip corpus encoder"),
        });
        let mut render_budget = generous_budget();
        let outcome = renderer
            .prepare(
                &device,
                &queue,
                &mut render_encoder,
                &mut font_system,
                &mut atlas,
                &viewport,
                groups,
                &mut swash_cache,
                &mut render_budget,
            )
            .expect("union/clip preparation");
        assert!(outcome.is_ready());
        {
            let mut pass = render_encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("cryoglyph union/clip corpus pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.render(&atlas, &viewport, &mut pass).unwrap();
        }
        queue.submit([render_encoder.finish()]);
        let (pixels, stride) = read_texture(&device, &queue, &output, WIDTH, HEIGHT, 4);
        assert_cells_equal(&pixels, stride, 0, 1);
        assert_clip(&pixels, stride, clip);

        // A narrow punctuation outline exercises the axis-specific padding
        // path. Tier 64 must retain a full 30px physical outline on a 32px
        // glyph instead of clipping at the rounded inner rectangle edge.
        let colon = shaped_buffer(&mut font_system, ":", 32.0);
        let wide_outline = EffectStyle {
            outline: Some(EffectOutline {
                color: [1.0, 1.0, 1.0, 1.0],
                width: 30.0,
            }),
            shadow: None,
        };
        assert_eq!(
            wide_outline.range_tier(32.0).unwrap(),
            crate::EffectRangeTier::Texels64,
        );
        let wide_output = output_texture(&device);
        let wide_view = wide_output.create_view(&TextureViewDescriptor::default());
        let mut wide_encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cryoglyph thin tier-64 corpus encoder"),
        });
        let mut wide_budget = generous_budget();
        let wide_outcome = renderer
            .prepare_group(
                &device,
                &queue,
                &mut wide_encoder,
                &mut font_system,
                &mut atlas,
                &viewport,
                [area(&colon, 180.0, 42.0, TextBounds::default())],
                wide_outline,
                &mut swash_cache,
                &mut wide_budget,
            )
            .expect("thin tier-64 preparation");
        assert!(wide_outcome.is_ready());
        let wide_group = renderer.groups[0];
        {
            let mut pass = wide_encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("cryoglyph thin tier-64 corpus pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &wide_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.render(&atlas, &viewport, &mut pass).unwrap();
        }
        queue.submit([wide_encoder.finish()]);
        let (wide_pixels, wide_stride) =
            read_texture(&device, &queue, &wide_output, WIDTH, HEIGHT, 4);
        assert_alpha_reaches_group_bounds(&wide_pixels, wide_stride, wide_group);

        // Force real atlas growth with a broad warm corpus, then retain it
        // through a generation-checked cross-window lease.
        let corpus = shaped_buffer(
            &mut font_system,
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!?@#$%&()[]{}",
            64.0,
        );
        let set = EffectCacheSet::from_text_areas(
            [area(&corpus, 0.0, 0.0, TextBounds::default())],
            EffectStyle {
                outline: Some(EffectOutline {
                    color: [1.0; 4],
                    width: 2.0,
                }),
                shadow: None,
            },
        )
        .unwrap();
        let mut growth_encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("cryoglyph growth corpus encoder"),
        });
        let mut growth_budget = EffectWorkBudget::new(192, u64::MAX, u64::MAX);
        let progress = atlas
            .ensure_cached(
                &device,
                &queue,
                &mut growth_encoder,
                &mut font_system,
                &set,
                EffectCacheBudget { max_misses: 192 },
                &mut growth_budget,
            )
            .unwrap();
        assert!(progress.is_ready(), "growth corpus: {progress:?}");
        queue.submit([growth_encoder.finish()]);
        device.poll(PollType::wait_indefinitely()).unwrap();
        assert!(atlas.stats().growths > 0);
        let lease = atlas.acquire_residency(&set).expect("complete warm lease");
        assert!(atlas.owns_lease(&lease));
        atlas.trim();
        assert_eq!(atlas.stats().resident_leases, 1);
        drop(lease);
        assert_eq!(atlas.stats().resident_leases, 0);

        write_manifest(&adapter_info, atlas.stats());
        let validation_error = validation.pop().await;
        assert!(
            validation_error.is_none(),
            "wgpu validation error: {validation_error:?}"
        );
    });
}

fn effect(width: f32) -> EffectStyle {
    EffectStyle {
        outline: Some(EffectOutline {
            color: [0.95, 0.25, 0.1, 0.9],
            width,
        }),
        shadow: Some(EffectShadow {
            color: [0.1, 0.25, 0.9, 0.65],
            offset: [5.0, 4.0],
            blur: width,
        }),
    }
}

fn generous_budget() -> EffectWorkBudget {
    EffectWorkBudget::new(32, u64::MAX, u64::MAX)
}

fn area<'a>(buffer: &'a TextBuffer, left: f32, top: f32, bounds: TextBounds) -> TextArea<'a> {
    TextArea {
        text: buffer.layout_runs(),
        left,
        top,
        scale: 1.0,
        bounds,
        default_color: Color::rgb(255, 255, 255),
    }
}

fn assert_mtsdf_semantics(atlas: &[u8], bytes_per_row: u32, glyph: &super::EffectGlyphToRender) {
    let mut alpha_below = false;
    let mut alpha_above = false;
    let mut median_below = false;
    let mut median_above = false;
    for y in 0..glyph.size[1] {
        for x in 0..glyph.size[0] {
            let atlas_x = glyph.atlas_position[0] + x;
            let atlas_y = glyph.atlas_position[1] + y;
            let offset = (atlas_y * bytes_per_row + atlas_x * 4) as usize;
            let channels = &atlas[offset..offset + 4];
            let mut rgb = [channels[0], channels[1], channels[2]];
            rgb.sort_unstable();
            let median = rgb[1];
            alpha_below |= channels[3] < 120;
            alpha_above |= channels[3] > 136;
            median_below |= median < 120;
            median_above |= median > 136;
        }
    }
    assert!(
        alpha_below && alpha_above,
        "alpha must encode true signed distance"
    );
    assert!(
        median_below && median_above,
        "RGB median must encode pseudo-distance"
    );
}

fn assert_cells_equal(bytes: &[u8], stride: u32, left: u32, right: u32) {
    for y in 0..HEIGHT {
        for x in 0..CELL as u32 {
            let a = (y * stride + (left * CELL as u32 + x) * 4) as usize;
            let b = (y * stride + (right * CELL as u32 + x) * 4) as usize;
            for (left, right) in bytes[a..a + 4].iter().zip(&bytes[b..b + 4]) {
                assert!(
                    left.abs_diff(*right) <= 1,
                    "translated duplicate union differs by more than one output LSB",
                );
            }
        }
    }
}

fn assert_clip(bytes: &[u8], stride: u32, clip: TextBounds) {
    let mut inside_coverage = false;
    for y in 0..HEIGHT as i32 {
        for x in (2 * CELL)..WIDTH as i32 {
            let offset = (y as u32 * stride + x as u32 * 4) as usize;
            let inside = x >= clip.left && x < clip.right && y >= clip.top && y < clip.bottom;
            if inside {
                inside_coverage |= bytes[offset + 3] != 0;
            } else {
                assert_eq!(&bytes[offset..offset + 4], &[0, 0, 0, 0]);
            }
        }
    }
    assert!(inside_coverage);
}

fn assert_alpha_reaches_group_bounds(bytes: &[u8], stride: u32, group: super::EffectGroupToRender) {
    let mut bounds = [u32::MAX, u32::MAX, 0, 0];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let offset = (y * stride + x * 4) as usize;
            if bytes[offset + 3] > 4 {
                bounds[0] = bounds[0].min(x);
                bounds[1] = bounds[1].min(y);
                bounds[2] = bounds[2].max(x + 1);
                bounds[3] = bounds[3].max(y + 1);
            }
        }
    }
    assert_ne!(bounds[0], u32::MAX, "wide punctuation effect is visible");

    let expected = [
        group.position[0].max(0) as u32,
        group.position[1].max(0) as u32,
        (group.position[0] + group.size[0] as i32).clamp(0, WIDTH as i32) as u32,
        (group.position[1] + group.size[1] as i32).clamp(0, HEIGHT as i32) as u32,
    ];
    for (actual, expected) in bounds.into_iter().zip(expected) {
        assert!(
            actual.abs_diff(expected) <= 2,
            "tier-64 alpha tail was clipped: actual={bounds:?}, expected={expected:?}",
        );
    }
}

fn output_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&TextureDescriptor {
        label: Some("cryoglyph MTSDF Metal corpus output"),
        size: Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

async fn metal_device() -> (wgpu::Device, wgpu::Queue, AdapterInfo) {
    let mut descriptor = InstanceDescriptor::new_without_display_handle();
    descriptor.backends = Backends::METAL;
    let instance = Instance::new(descriptor);
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .await
        .expect("the ignored Metal corpus requires a native Metal adapter");
    let info = adapter.get_info();
    assert_eq!(info.backend, wgpu::Backend::Metal);
    let (device, queue) = adapter
        .request_device(&DeviceDescriptor::default())
        .await
        .expect("Metal device creation should succeed");
    (device, queue, info)
}

fn deterministic_font_system() -> FontSystem {
    let mut database = fontdb::Database::new();
    database.load_font_data(INTER_BOLD.to_vec());
    database.set_sans_serif_family("Inter");
    FontSystem::new_with_locale_and_db("en-US".to_owned(), database)
}

fn shaped_buffer(font_system: &mut FontSystem, text: &str, font_size: f32) -> TextBuffer {
    let mut buffer = TextBuffer::new(font_system, Metrics::new(font_size, font_size * 1.25));
    buffer.set_size(Some(4_096.0), Some(160.0));
    buffer.set_text(
        text,
        &Attrs::new().family(Family::SansSerif).weight(Weight::BOLD),
        Shaping::Advanced,
        None,
    );
    buffer.shape_until_scroll(font_system, false);
    buffer
}

fn read_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
) -> (Vec<u8>, u32) {
    let unpadded = width * bytes_per_pixel;
    let bytes_per_row =
        unpadded.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT;
    let readback = device.create_buffer(&BufferDescriptor {
        label: Some("cryoglyph MTSDF Metal readback"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("cryoglyph MTSDF Metal readback encoder"),
    });
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &readback,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let (sender, receiver) = mpsc::channel();
    readback
        .slice(..)
        .map_async(MapMode::Read, move |result| sender.send(result).unwrap());
    device.poll(PollType::wait_indefinitely()).unwrap();
    receiver.recv().unwrap().unwrap();
    let bytes = readback.slice(..).get_mapped_range().to_vec();
    readback.unmap();
    (bytes, bytes_per_row)
}

fn write_manifest(adapter: &AdapterInfo, stats: crate::EffectAtlasStats) {
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target"));
    let directory = target.join("cryoglyph-effect-gpu").join("metal-mtsdf");
    std::fs::create_dir_all(&directory).unwrap();
    let body = format!(
        "adapter={}\nbackend={:?}\nformat=Rgba8Unorm\ntexels_per_em=64\nrange_tiers=4,8,16,32,64\natlas_size={}\ngrowths={}\nmtsdf_builds={}\ngenerated_texels={}\ngenerated_work={}\nupload_calls={}\n",
        adapter.name,
        adapter.backend,
        stats.atlas_size,
        stats.growths,
        stats.mtsdf_builds,
        stats.generated_texels,
        stats.generated_work,
        stats.upload_calls,
    );
    std::fs::write(directory.join("manifest.txt"), body).unwrap();
}
