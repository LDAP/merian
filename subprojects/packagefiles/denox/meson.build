project('denox')

py = import('python').find_installation()
cmake_build_dir = meson.current_build_dir() / 'cmake'
install_dir = get_option('libexecdir') / 'merian' / 'denox'
denox_executable = cmake_build_dir / 'bin' / 'denox'
installed_denox_executable = get_option('prefix') / install_dir / 'bin' / 'denox'

# denox is a separate process, so it is always built optimized
denox = custom_target('denox',
    output: 'denox.stamp',
    command: [py, files('build.py'), find_program('cmake'),
        meson.current_source_dir(), cmake_build_dir, '@OUTPUT@'],
    console: true,
    build_by_default: true,
    build_always_stale: true)

meson.add_install_script(py, files('install.py'), cmake_build_dir, install_dir)
