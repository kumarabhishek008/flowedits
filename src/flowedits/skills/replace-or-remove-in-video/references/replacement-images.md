# Making a good replacement image

- **Match the target's aspect ratio.** The reply from `open_video` / `locate_target` includes
  `example_detection.bbox` (`[x, y, width, height]`) and the target image's `size`. Make the
  replacement the same shape. Otherwise `fit` decides what happens: `cover` crops (the default),
  `contain` pads with transparency, and `stretch` distorts.
- **Resolution:** at least the target's on-screen size. 2× is better, because the replacement is
  scaled down and warped onto the target in each frame.
- **Transparency:** a PNG with transparent areas works. The original target is erased under the
  transparent parts first, so it doesn't show through.
- **Different images over time:** put them in one folder, named so they sort in order (`01.png`,
  `02.png`, …), and pass the folder as `replacement_path`. `frames_per_image` sets how many frames each
  image stays on screen. By default they're spread evenly.
- **Soft edges:** `feather` (pixels). For a slightly larger cover area, use `padding`.
