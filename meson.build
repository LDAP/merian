project(
    'merian',
    ['cpp', 'c'],
    version : run_command(['git', 'describe', '--tags', '--abbrev=0'], check: true).stdout().strip(),
    default_options : [
        'warning_level=3',
        'cpp_std=c++20',
        'b_lto=true',
        'b_ndebug=if-release',
    ],
    meson_version: '>=1.9.0',
)

# attempt to stick to Vulkan SDK versions (vulkan-sdk-X.X.XXX.X tags and update the version in the wrap file).
vulkan_target_api_version = '1.4.350'
# update together with SPIRV-Reflect, SPIRV-headers and glslang wrap
spirv_headers_version = 'vulkan-sdk-1.4.350.1'

cmake = import('cmake')
py = import('python').find_installation('python3')
fs = import('fs')

ccx = meson.get_compiler('cpp')

# export all objects on windows
is_msvc = ccx.get_argument_syntax() == 'msvc'
gen_def_py = files('scripts/gen_def.py')
# gen_def.py reads the COFF symbol table, which /GL (LTCG) objects do not carry
no_lto = ['b_lto=false']

if get_option('loglevel') == 'auto'
    if get_option('buildtype').startswith('debug')
        add_project_arguments('-DSPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_DEBUG', language : 'cpp')
    endif
else
    add_project_arguments('-DSPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_' + get_option('loglevel').to_upper(), language : 'cpp')
endif

global_args = [
    # Vulkan dynamic loader (VULKAN_HPP_DEFAULT_DISPATCHER initialized in Context)
    '-DVULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1',
    # Guides the default optimization of the runtime shader compiler 
    '-DMERIAN_BUILD_OPTIMIZATION=@0@'.format(get_option('optimization')),

    # Vulkan uses [0, 1] for depth instead of [-1, 1] like OpenGL
    '-DGLM_FORCE_DEPTH_ZERO_TO_ONE',
    '-DGLM_FORCE_SWIZZLE=1'
]

# the dynamic dispatcher storage lives in merian-core's dll; consumers import it
if is_msvc
    global_args += ['-DVULKAN_HPP_STORAGE_SHARED']
endif

if get_option('profiling')
  global_args += ['-DMERIAN_PROFILER_ENABLED']
endif

commit = run_command('git', 'rev-parse', 'HEAD', check: true)
version_split = meson.project_version().split('.')
add_project_arguments('-DMERIAN_VERSION="@0@ (@1@)"'.format(meson.project_version(), commit.stdout().strip()), language : 'cpp')
add_project_arguments('-DMERIAN_VERSION_MAJOR=@0@'.format(version_split[0]), language : 'cpp')
add_project_arguments('-DMERIAN_VERSION_MINOR=@0@'.format(version_split[1]), language : 'cpp')
add_project_arguments('-DMERIAN_VERSION_PATCH=@0@'.format(version_split[2]), language : 'cpp')
add_project_arguments('-DMERIAN_PROJECT_NAME="@0@"'.format(meson.project_name()), language : 'cpp')

add_project_arguments('-DMERIAN_INSTALL_PREFIX="@0@"'.format(get_option('prefix')), language : 'cpp')
add_project_arguments('-DMERIAN_INCLUDE_DIR_NAME="@0@"'.format(get_option('includedir')), language : 'cpp')
add_project_arguments('-DMERIAN_DATA_DIR_NAME="@0@"'.format(get_option('datadir')), language : 'cpp')
add_project_arguments('-DMERIAN_DEVELOPMENT_INCLUDE_DIR="@0@"'.format(join_paths(meson.current_source_dir(), 'include')), language : 'cpp')


# Dependencies
vulkan = dependency('vulkan', version: ['>=' + vulkan_target_api_version])

spirv_headers_subp = cmake.subproject('SPIRV-Headers')
spirv_headers = spirv_headers_subp.dependency('SPIRV-Headers')
meson.override_dependency('SPIRV-Headers', spirv_headers)

fmt = dependency('fmt', version : ['>=12.1.0'], fallback : ['fmt', 'fmt_dep'])
spdlog = dependency('spdlog', version : ['>=1.17.0'], fallback : ['spdlog', 'spdlog_dep'], default_options : ['external_fmt=enabled'])
spirv_reflect = dependency('spirv-reflect', fallback: ['spirv-reflect', 'spirv_reflect_dep'])
glfw = dependency('glfw3', version: ['>=3.4.0'], required: get_option('glfw'), fallback: ['glfw', 'glfw_dep'])
if get_option('glfw').enable_auto_if(glfw.found()).enabled()
    global_args += ['-DMERIAN_GLFW_ENABLED']
endif
subprocess = dependency('subprocess', version: ['>=0.4.0'], required: false)
if not subprocess.found()
    # Built from the CMake wrap; force PIC so it can be linked into the shared merian libraries.
    subprocess_options = cmake.subproject_options()
    subprocess_options.add_cmake_defines({'CMAKE_POSITION_INDEPENDENT_CODE': true})
    subprocess_subp = cmake.subproject('subprocess', options: subprocess_options)
    subprocess = subprocess_subp.dependency('subprocess')
endif
glm = dependency('glm', fallback : ['glm', 'glm_dep'], version: ['>=1.0.3'])
tol = dependency('tinyobjloader', required: false)
if not tol.found()
    # Built from the CMake wrap; force PIC so it can be linked into the shared merian libraries.
    tol_options = cmake.subproject_options()
    tol_options.add_cmake_defines({'CMAKE_POSITION_INDEPENDENT_CODE': true})
    tol_subp = cmake.subproject('tinyobjloader', options: tol_options)
    tol = tol_subp.dependency('tinyobjloader')
endif
tinygltf = dependency('tinygltf', required: get_option('gltf'), fallback: ['tinygltf', 'tinygltf_dep'])
if get_option('gltf').enable_auto_if(tinygltf.found()).enabled()
    global_args += ['-DMERIAN_GLTF_ENABLED']
endif
ufbx = dependency('ufbx', required: get_option('fbx'), fallback: ['ufbx', 'ufbx_dep'])
if get_option('fbx').enable_auto_if(ufbx.found()).enabled()
    global_args += ['-DMERIAN_FBX_ENABLED']
endif
miniply = dependency('miniply', required: get_option('pbrt'), fallback: ['miniply', 'miniply_dep'])
zlib = dependency('zlib', required: get_option('pbrt'), fallback: ['zlib', 'zlib_dep'])
pbrt_enabled = get_option('pbrt').enable_auto_if(miniply.found() and zlib.found()).enabled()
if pbrt_enabled
    global_args += ['-DMERIAN_PBRT_ENABLED']
endif
imgui = dependency('imgui', version: ['>=1.92.6'], fallback: ['imgui', 'imgui_dep'], static: true)
nlohmann_json = dependency('nlohmann_json', version: ['>=3.11.3'], fallback: ['nlohmann_json', 'nlohmann_json_dep'])
vma = dependency('VulkanMemoryAllocator', version: ['>=3.3.0'], fallback: ['VulkanMemoryAllocator', 'VulkanMemoryAllocator_dep'], default_options : ['static_functions=false', 'dynamic_functions=true'])
stb = dependency('stb', fallback: ['stb', 'stb_dep'], default_options : ['stb_libraries=[\'stb_image\', \'stb_image_write\']'])
tinyexr = dependency('tinyexr', required: get_option('exr'), fallback: ['tinyexr', 'tinyexr_dep'])
if get_option('exr').enable_auto_if(tinyexr.found()).enabled()
    global_args += ['-DMERIAN_EXR_ENABLED']
endif
flatbuffers = dependency('flatbuffers', required: get_option('denox'), fallback: ['flatbuffers', 'flatbuffers_dep'])
flatc = find_program('flatc', required: get_option('denox').disable_auto_if(not flatbuffers.found()))
denox_enabled = flatbuffers.found() and flatc.found()
if denox_enabled
    global_args += ['-DMERIAN_DENOX_ENABLED']
    denox_compiler = subproject('denox', required: false)
    if denox_compiler.found()
        add_project_arguments('-DMERIAN_DENOX_EXECUTABLE="@0@"'.format(
            denox_compiler.get_variable('denox_executable')), language : 'cpp')
        add_project_arguments('-DMERIAN_DENOX_INSTALLED_EXECUTABLE="@0@"'.format(
            denox_compiler.get_variable('installed_denox_executable')), language : 'cpp')
    endif
endif
oidn_weights = meson.current_source_dir() / 'subprojects' / 'oidn-weights'
if get_option('oidn').enabled()
    if not denox_enabled
        error('oidn needs denox')
    endif
    run_command(py, files('scripts/download_oidn_weights.py'), oidn_weights, check: true)
endif
if denox_enabled and get_option('oidn').allowed() and fs.is_dir(oidn_weights)
    add_project_arguments('-DMERIAN_OIDN_WEIGHTS_DIR="@0@"'.format(oidn_weights), language : 'cpp')
    install_subdir('subprojects/oidn-weights',
        install_dir: join_paths(get_option('datadir'), 'merian', 'oidn'), strip_directory: true)
endif
# The NGX SDK is a proprietary 717 MB download: auto takes it only if it is already present.
ngx = dependency('', required: false)
if get_option('dlss').allowed()
    ngx_directory = fs.read('subprojects/ngx.wrap').split('directory = ')[1].split('\n')[0].strip()
    ngx = dependency('ngx', required: get_option('dlss'),
        allow_fallback: get_option('dlss').enabled() or fs.is_dir('subprojects' / ngx_directory))
endif
if ngx.found()
    global_args += ['-DMERIAN_NGX_ENABLED']
endif
libavcodec = dependency('libavcodec', version: ['>=61.0.0'], required: get_option('ffmpeg'))
libavformat = dependency('libavformat', version: ['>=61.0.0'], required: get_option('ffmpeg'))
libavutil = dependency('libavutil', version: ['>=59.0.0'], required: get_option('ffmpeg'))
ffmpeg = []
ffmpeg_enabled = get_option('ffmpeg').enable_auto_if(
    libavcodec.found() and libavformat.found() and libavutil.found()).enabled()
if ffmpeg_enabled
    ffmpeg = [libavcodec, libavformat, libavutil]
    global_args += ['-DMERIAN_FFMPEG_ENABLED']
endif
sdl3 = dependency('sdl3', version: ['>=3.4.0'], required: get_option('sdl'), fallback: ['sdl3', 'sdl3_dep'])
if get_option('sdl').enable_auto_if(sdl3.found()).enabled()
    global_args += ['-DMERIAN_SDL_ENABLED']
endif
glslc = find_program('glslangValidator', required: false)
glslang = dependency('glslang', version: ['>=16.2.0'], required: false, method: 'cmake',
    modules: ['glslang::glslang', 'glslang::glslang-default-resource-limits', 'glslang::SPIRV'])
if glslang.found()
    # glslang::SPIRV depends on SPIRV-Tools but there may be no cmake config for it,
    # so meson's cmake integration doesn't resolve the transitive dependency automatically.
    # see https://github.com/mesonbuild/meson/issues/8232
    glslang = declare_dependency(dependencies: [glslang,
        ccx.find_library('SPIRV-Tools', required: false),
        ccx.find_library('SPIRV-Tools-opt', required: false),
        ccx.find_library('SPIRV-Tools-link', required: false),
    ])
endif
shader_generator_deps = []
if not glslc.found() or (not glslang.found() and get_option('glslang').enabled())
    glslang_options = cmake.subproject_options()
    glslang_options.add_cmake_defines({'GLSLANG_TESTS': false})
    glslang_options.add_cmake_defines({'GLSLANG_ENABLE_INSTALL': false})
    glslang_options.add_cmake_defines({'ENABLE_SPIRV': true})
    glslang_options.set_install(false)
    # installs as glslang_standalone
    # glslang_options.set_install(true, target: 'glslang-standalone')
    glslang_subp = cmake.subproject('glslang', options: glslang_options)
    glslc = glslang_subp.target('glslang-standalone')
    glslang = declare_dependency(dependencies: [
        glslang_subp.dependency('glslang'),
        glslang_subp.dependency('glslang-default-resource-limits'),
        glslang_subp.dependency('SPIRV'),
    ])
    shader_generator_deps = [glslc]
endif
if get_option('glslang').enable_auto_if(glslang.found()).enabled()
    global_args += ['-DMERIAN_GLSLANG_ENABLED']
endif
glslc_path = glslc.full_path()

slang_min_version = '>=2026.19'
slang = dependency('slang', version: slang_min_version, fallback: ['slang', 'slang_dep'])
python = py.dependency(required: get_option('python'))
# the system nanobind only ships a CMake config, which provides no usable meson dependency
nanobind = dependency('nanobind', method: 'pkg-config', fallback: ['nanobind', 'nanobind_dep'],
                      required: get_option('python').disable_auto_if(not python.found()))
python_enabled = python.found() and nanobind.found()
slangc = find_program('slangc', version: slang_min_version, version_argument: '-version',
                      required: false)
if not slangc.found()
    slangc = subproject('slang').get_variable('slangc')
endif

generator_scripts = [
    'scripts/generate_enum_string_map.py',
    'scripts/generate_extensions.py',
    'scripts/generate_features.py',
    'scripts/generate_properties.py',
    'scripts/generate_spirv.py',
]
message('Generating Vulkan code generators for version v@0@...'.format(vulkan_target_api_version))
foreach script : generator_scripts
    message(run_command(
        py, meson.current_source_dir() / script,
        env: {
            'VULKAN_SPEC_VERSION': 'v' + vulkan_target_api_version,
            'SPIRV_HEADERS_VERSION': spirv_headers_version,
            'MERIAN_BUILD_DIR': meson.global_build_root(),
        },
        check: true
    ).stdout())
endforeach


project_root = meson.current_source_dir()
inc_dirs = [
    include_directories('./include'),
]
spv_compile_script = [
    meson.project_source_root() + '/scripts/compile_shader.py',
    '--glslc_path', glslc_path,
    '--slangc_path', slangc.full_path(),
    '--optimization', get_option('optimization')
]
spv_compiler_args = ['-I' + meson.project_source_root()]
spv_compiler_args += ['-I' + join_paths(project_root, 'src')]
spv_compiler_args += ['-I' + join_paths(project_root, 'include')]
spv_compiler_args += ['--depfile', '@DEPFILE@']
if get_option('buildtype').startswith('debug')
    spv_compiler_args += ['-g']
endif

shader_generator = generator(
    py,
    output: ['@PLAINNAME@.spv.h', '@PLAINNAME@.spv.c'],
    depfile: '@PLAINNAME@.d',
    arguments: spv_compile_script + ['@INPUT@', '@OUTPUT0@', '@OUTPUT1@'] + spv_compiler_args + ['@EXTRA_ARGS@'],
    depends: shader_generator_deps
)


add_project_arguments(global_args, language: 'cpp')

subdir('src/merian')
subdir('src/merian-shaders')
subdir('src/merian-graph')

merian_dep = declare_dependency(
    compile_args: global_args,
    link_with : [merian_lib, merian_shaders_lib, merian_graph_lib],
    include_directories : inc_dirs,
    dependencies : [
        fmt,
        glfw.found() ? glfw : [],
        glm,
        glslang,
        imgui,
        nlohmann_json,
        slang,
        spdlog,
        spirv_reflect,
        tinygltf,
        tol,
        ffmpeg,
        vma,
        vulkan,
    ]
)

python_package_dir = meson.current_build_dir() / 'src' / 'merian-python'
subdir('src/merian-python')
if python_enabled
    devenv = environment()
    devenv.prepend('PYTHONPATH', python_package_dir)
    meson.add_devenv(devenv)
endif

# Let external plugin projects consume merian without vendoring. Use build/meson-uninstalled for
# building against the build tree directly.
pkgconfig = import('pkgconfig')
pkgconfig.generate(
    libraries: [merian_lib, merian_shaders_lib, merian_graph_lib],
    name: 'merian',
    filebase: 'merian',
    description: 'Merian Vulkan development framework',
    extra_cflags: global_args,
    requires: ['vulkan', fmt, spdlog, nlohmann_json],
)
meson.override_dependency('merian', merian_dep)

# Build any plugin cloned into subprojects/ (merian-plugin-* directories).
plugin_names = run_command(py, '-c',
    'import os, sys; d = sys.argv[1]; print(chr(10).join(sorted(n for n in os.listdir(d) if n.startswith("merian-plugin-") and os.path.isfile(os.path.join(d, n, "meson.build")))))',
    meson.project_source_root() / 'subprojects', check: true).stdout().strip()

foreach name : plugin_names.split('\n')
    if name != ''
        subproject(name, required: false)
    endif
endforeach

install_subdir('include', install_dir: get_option('includedir'), strip_directory: true)
install_subdir('examples', install_dir: join_paths(get_option('datadir'), 'merian'),
               exclude_directories: ['__pycache__', 'gui/__pycache__', 'lib/__pycache__'])
install_data('scripts/compile_shader.py',
             install_dir: join_paths(get_option('datadir'), 'merian', 'scripts'))

if get_option('tests')
    subdir('tests')
endif
