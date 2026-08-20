<div align="center">

# cryoglyph

[![Crates.io](https://img.shields.io/crates/v/cryoglyph.svg)](https://crates.io/crates/cryoglyph)
[![License](https://img.shields.io/crates/l/cryoglyph.svg)](https://github.com/iced-rs/cryoglyph/blob/master/LICENSE)
[![Downloads](https://img.shields.io/crates/d/cryoglyph.svg)](https://crates.io/crates/cryoglyph)
[![Test Status](https://img.shields.io/github/actions/workflow/status/iced-rs/cryoglyph/test.yml?branch=master&event=push&label=test)](https://github.com/iced-rs/cryoglyph/actions)
[![Discord Server](https://img.shields.io/discord/628993209984614400?label=&labelColor=6A7EC2&logo=discord&logoColor=ffffff&color=7389D8)](https://discord.gg/3xZJ65GAhd)

Fast, simple 2D text rendering for [`wgpu`](https://github.com/gfx-rs/wgpu).

</div>

## What is this?
A fork of [`glyphon`], mainly used by [`iced`].

[`glyphon`]: https://github.com/grovesNL/glyphon
[`iced`]: https://github.com/iced-rs/iced

## Vector text effects

This fork can render bounded outline and shadow unions behind native hinted
text. Effect glyphs use a separate, size-independent RGBA MTSDF atlas:

- glyph outlines are sampled at 64 texels/em and reused across physical font
  sizes;
- RGB stores multi-channel pseudo-distance for sharp outlines, while alpha
  stores true signed distance for shadows and artifact correction;
- one-sided range tiers are 4, 8, 16, 32, and 64 texels;
- GPU generation is governed by explicit per-frame and per-glyph work caps;
- preparation is all-or-nothing and reports an observable fallback reason so
  the caller can retain its whole-group CPU compositor;
- generation-checked residency leases keep required warm sets safe across
  windows and atlas trimming.

The native text fill still uses cryoglyph's normal mask/color atlas. MTSDF is
only used for effects; unsupported color/bitmap/SVG glyphs, small text, and
bounded-work failures deliberately route to the caller's CPU fallback.

## License
This project is licensed under either [Apache License, Version 2.0](LICENSE-APACHE), [zlib License](LICENSE-ZLIB), or [MIT License](LICENSE-MIT), at your option.

## Contribution
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this project by you, as defined in the Apache 2.0 license, shall be triple licensed as above, without any additional terms or conditions.
