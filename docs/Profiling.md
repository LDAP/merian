### Performance profiling

Some merian functions take a `merian::ProfilerHandle`. Profiling is compiled in unless the meson option `profiling` (default `true`) is switched off, `-Dmerian:profiling=false` where merian is a subproject:

```bash
meson configure build -Dprofiling=false
```
