# Vision shape/colour/count probe — `lightning_vision`

- **Model ID:** `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`
- **Revision:** `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702`
- **Images evaluated:** `24` (`640 x 480`, 4 questions per image = `96` decisions)
- **Max images / base budget / re-read budget:** `8` / `1,638,400` px (`1.64 MP`) / `3,276,800` px (`3.28 MP`, `image_reread_below=0.8`)
- **Latency p50 (4 questions / image):** `1884.1 ms`
- **Peak Metal memory:** 3.87 GB (`3,873,868,403` bytes)

| Question | Primitive | Accuracy |
| --- | --- | ---: |
| Shape (`circle`, `square`, `triangle`) | `choice` | `1.0000` (`24/24`) |
| Colour (`red`, `blue`, `green`) | `choice` | `1.0000` (`24/24`) |
| Object count (`one`..`four`) | `score` | `1.0000` (`24/24`) |
| More than N objects | `boolean` | `0.9583` (`23/24`) |
