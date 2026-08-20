const MAX_EFFECT_GLYPHS: u32 = 8u;

struct VertexInput {
    @builtin(vertex_index) vertex_index: u32,
    @location(0) position: vec2<i32>,
    @location(1) size: vec2<u32>,
    @location(2) glyph_range: vec2<u32>,
    @location(3) outline_color: vec4<f32>,
    @location(4) shadow_color: vec4<f32>,
    @location(5) options: vec4<f32>,
    @location(6) depth: f32,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) glyph_range: vec2<u32>,
    @location(1) @interpolate(flat) outline_color: vec4<f32>,
    @location(2) @interpolate(flat) shadow_color: vec4<f32>,
    @location(3) @interpolate(flat) options: vec4<f32>,
};

struct EffectGlyph {
    screen_position: vec2<f32>,
    screen_size: vec2<f32>,
    atlas_position: vec2<u32>,
    size: vec2<u32>,
    clip_min: vec2<i32>,
    clip_max: vec2<i32>,
    font_size: f32,
    range_em: f32,
    span_alpha: f32,
    range_texels: f32,
};

struct Params {
    screen_resolution: vec2<u32>,
    _pad: vec2<u32>,
};

@group(0) @binding(0)
var effect_atlas: texture_2d<f32>;

@group(1) @binding(0)
var<storage, read> glyphs: array<EffectGlyph>;

@group(1) @binding(1)
var<uniform> params: Params;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    let corner = vec2<u32>(input.vertex_index & 1u, (input.vertex_index >> 1u) & 1u);
    let pixel = input.position + vec2<i32>(input.size * corner);
    var output: VertexOutput;
    output.position = vec4<f32>(
        2.0 * vec2<f32>(pixel) / vec2<f32>(params.screen_resolution) - 1.0,
        input.depth,
        1.0,
    );
    output.position.y *= -1.0;
    output.glyph_range = input.glyph_range;
    output.outline_color = input.outline_color;
    output.shadow_color = input.shadow_color;
    output.options = input.options;
    return output;
}

fn fetch_glyph_mtsdf(glyph: EffectGlyph, texel: vec2<i32>) -> vec4<f32> {
    // The one-texel allocation gutter is never sampled: every bilinear tap is
    // checked against this glyph's own generated rectangle first.
    if any(texel < vec2<i32>(0)) || any(texel >= vec2<i32>(glyph.size)) {
        return vec4<f32>(0.0);
    }
    return textureLoad(effect_atlas, vec2<i32>(glyph.atlas_position) + texel, 0);
}

fn sample_glyph_mtsdf(
    glyph: EffectGlyph,
    sample_position: vec2<f32>,
    output_position: vec2<f32>,
) -> vec4<f32> {
    if any(output_position < vec2<f32>(glyph.clip_min))
        || any(output_position >= vec2<f32>(glyph.clip_max)) {
        return vec4<f32>(0.0);
    }
    let local = (sample_position - glyph.screen_position) / glyph.screen_size;
    let centered = local * vec2<f32>(glyph.size) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(centered));
    let fraction = fract(centered);
    let top = mix(
        fetch_glyph_mtsdf(glyph, base),
        fetch_glyph_mtsdf(glyph, base + vec2<i32>(1, 0)),
        fraction.x,
    );
    let bottom = mix(
        fetch_glyph_mtsdf(glyph, base + vec2<i32>(0, 1)),
        fetch_glyph_mtsdf(glyph, base + vec2<i32>(1, 1)),
        fraction.x,
    );
    return mix(top, bottom, fraction.y);
}

fn median3(value: vec3<f32>) -> f32 {
    return max(min(value.r, value.g), min(max(value.r, value.g), value.b));
}

fn corrected_outline_distance(sample: vec4<f32>, glyph: EffectGlyph) -> f32 {
    let pseudo = median3(sample.rgb);
    let disagreement = max(max(sample.r, sample.g), sample.b)
        - min(min(sample.r, sample.g), sample.b);
    // One encoded texel is 1/(2*range_texels). Large channel disagreement is
    // characteristic of acute-corner/error-coloring artifacts. In that case
    // use alpha's independently computed true signed distance.
    let correction_threshold = 1.5 / (2.0 * glyph.range_texels);
    let encoded = select(pseudo, sample.a, disagreement > correction_threshold);
    return (encoded - 0.5) * (2.0 * glyph.range_em) * glyph.font_size;
}

fn true_distance(sample: vec4<f32>, glyph: EffectGlyph) -> f32 {
    return (sample.a - 0.5) * (2.0 * glyph.range_em) * glyph.font_size;
}

fn outline_group_coverage(
    sample_position: vec2<f32>,
    output_position: vec2<f32>,
    glyph_range: vec2<u32>,
    width: f32,
) -> f32 {
    var coverage = 0.0;
    for (var local_index = 0u; local_index < MAX_EFFECT_GLYPHS; local_index += 1u) {
        if local_index >= glyph_range.y {
            break;
        }
        let glyph = glyphs[glyph_range.x + local_index];
        let sample = sample_glyph_mtsdf(glyph, sample_position, output_position);
        let distance = corrected_outline_distance(sample, glyph);
        let glyph_coverage = glyph.span_alpha
            * smoothstep(-width - 0.5, -width + 0.5, distance);
        coverage = max(coverage, glyph_coverage);
    }
    return coverage;
}

fn shadow_group_coverage(
    sample_position: vec2<f32>,
    output_position: vec2<f32>,
    glyph_range: vec2<u32>,
    blur: f32,
) -> f32 {
    var coverage = 0.0;
    let feather = max(blur, 0.5);
    for (var local_index = 0u; local_index < MAX_EFFECT_GLYPHS; local_index += 1u) {
        if local_index >= glyph_range.y {
            break;
        }
        let glyph = glyphs[glyph_range.x + local_index];
        let sample = sample_glyph_mtsdf(glyph, sample_position, output_position);
        let distance = true_distance(sample, glyph);
        let glyph_coverage = glyph.span_alpha * smoothstep(-feather, feather, distance);
        coverage = max(coverage, glyph_coverage);
    }
    return coverage;
}

fn over(under: vec4<f32>, color: vec4<f32>, coverage: f32) -> vec4<f32> {
    let safe_color = clamp(color, vec4<f32>(0.0), vec4<f32>(1.0));
    let alpha = clamp(safe_color.a * coverage, 0.0, 1.0);
    return vec4<f32>(
        safe_color.rgb * alpha + under.rgb * (1.0 - alpha),
        alpha + under.a * (1.0 - alpha),
    );
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let outline_coverage = outline_group_coverage(
        input.position.xy,
        input.position.xy,
        input.glyph_range,
        input.options.x,
    );
    let shadow_position = input.position.xy - input.options.yz;
    let shadow_coverage = shadow_group_coverage(
        shadow_position,
        input.position.xy,
        input.glyph_range,
        input.options.w,
    );

    var result = over(vec4<f32>(0.0), input.shadow_color, shadow_coverage);
    result = over(result, input.outline_color, outline_coverage);
    return result;
}
