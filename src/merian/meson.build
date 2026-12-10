merian_src = files(
    'io/dds.cpp',
    'io/file_loader.cpp',
    'io/image_io.cpp',
    'io/tinyobj.cpp',
    'plugin/plugins.cpp',
    'utils/audio/audio_device.cpp',
    'utils/dynamic_library.cpp',
    'utils/camera/camera.cpp',
    'utils/camera/camera_animator.cpp',
    'utils/camera/camera_controller.cpp',
    'utils/concurrent/thread_pool.cpp',
    'utils/imgui_spdlog_sink.cpp',
    'utils/input_controller.cpp',
    'utils/input_controller_dummy.cpp',
    'utils/normal_encoding.cpp',
    'utils/properties.cpp',
    'utils/properties_imgui.cpp',
    'utils/properties_json_dump.cpp',
    'utils/properties_json_load.cpp',
    'utils/renderdoc.cpp',
    'utils/stopwatch.cpp',
    'vk/command/caching_command_pool.cpp',
    'vk/command/command_buffer.cpp',
    'vk/command/command_pool.cpp',
    'vk/command/queue.cpp',
    'vk/command/submission.cpp',
    'vk/descriptors/descriptor_buffer.cpp',
    'vk/descriptors/descriptor_container.cpp',
    'vk/descriptors/descriptor_pool.cpp',
    'vk/descriptors/descriptor_set.cpp',
    'vk/descriptors/descriptor_set_layout.cpp',
    'vk/descriptors/push_descriptor_set.cpp',
    'vk/context.cpp',
    'vk/device.cpp',
    'vk/instance.cpp',
    'vk/physical_device.cpp',
    'vk/extension/extension.cpp',
    'vk/extension/extension_device_fault.cpp',
    'vk/extension/extension_host_windows.cpp',
    'vk/extension/extension_registry.cpp',
    'vk/extension/extension_resources.cpp',
    'vk/extension/extension_vk_debug_utils.cpp',
    'vk/extension/extension_vk_layer_settings.cpp',
    'vk/extension/extension_vk_validation_layers.cpp',
    'vk/extension/extension_vma.cpp',
    'vk/extension/ngx/dlss.cpp',
    'vk/extension/ngx/extension_dlss.cpp',
    'vk/extension/ngx/extension_ngx.cpp',
    'vk/utils/vulkan_extensions.cpp',
    'vk/utils/vulkan_features.cpp',
    'vk/utils/vulkan_properties.cpp',
    'vk/utils/vulkan_spirv.cpp',
    'vk/memory/bump_memory_allocator.cpp',
    'vk/memory/frame_staging_block.cpp',
    'vk/memory/memory_allocator.cpp',
    'vk/memory/memory_allocator_tracking.cpp',
    'vk/memory/memory_allocator_transient.cpp',
    'vk/memory/memory_allocator_vma.cpp',
    'vk/memory/memory_suballocator_vma.cpp',
    'vk/memory/resource_allocations.cpp',
    'vk/memory/resource_allocator.cpp',
    'vk/memory/staging_memory_manager.cpp',
    'vk/pipeline/pipeline_graphics_builder.cpp',
    'vk/pipeline/pipeline_ray_tracing_builder.cpp',
    'vk/pipeline/specialization_info_builder.cpp',
    'vk/raytrace/as_builder_blas.cpp',
    'vk/raytrace/shader_binding_table.cpp',
    'vk/raytrace/as_builder_tlas.cpp',
    'vk/raytrace/as_compressor.cpp',
    'vk/raytrace/micromap_builder.cpp',
    'vk/renderpass/renderpass.cpp',
    'vk/renderpass/renderpass_builder.cpp',
    'vk/sampler/sampler_pool.cpp',
    'vk/sync/semaphore_timeline.cpp',
    'vk/utils/barriers.cpp',
    'vk/utils/host_copy.cpp',
    'vk/utils/image_export.cpp',
    'vk/utils/profiler.cpp',
    'vk/utils/vk_enums.cpp',
    'vk/window/host_swapchain.cpp',
    'vk/window/host_window.cpp',
    'vk/window/surface_swapchain.cpp',
    'vk/window/swapchain.cpp',
    'vk/window/window.cpp',
)

if get_option('glfw').enable_auto_if(glfw.found()).enabled()
    merian_src += files(
        'vk/extension/glfw/extension_glfw.cpp',
        'vk/extension/glfw/glfw_window.cpp',
    )
endif

if ngx.found()
    merian_src += files('vk/extension/ngx/ngx.cpp')
endif

if ffmpeg_enabled
    merian_src += files(
        'vk/extension/ffmpeg/extension_ffmpeg.cpp',
        'vk/extension/ffmpeg/ffmpeg_video_decoder.cpp',
        'vk/extension/ffmpeg/ffmpeg_video_device.cpp',
        'vk/extension/ffmpeg/ffmpeg_video_encoder.cpp',
        'vk/extension/ffmpeg/ffmpeg_video_frame.cpp',
    )
endif

if get_option('sdl').enable_auto_if(sdl3.found()).enabled()
    merian_src += files(
        'vk/extension/sdl/extension_sdl.cpp',
        'vk/extension/sdl/extension_sdl_audio.cpp',
        'vk/extension/sdl/extension_sdl_video.cpp',
        'vk/extension/sdl/sdl_audio_device.cpp',
        'vk/extension/sdl/sdl_window.cpp',
    )
endif

subdir('shader')
subdir('vk/imgui')

# dlopen/dlsym live in libdl on older glibc; folded into libc on glibc >= 2.34 and absent on
# Windows. Optional so it is simply skipped where not present.
dl_dep = ccx.find_library('dl', required: false)

merian_deps = [
    dl_dep,
    ffmpeg,
    fmt,
    glfw,
    glm,
    glslang,
    imgui,
    ngx,
    nlohmann_json,
    sdl3,
    slang,
    spdlog,
    spirv_reflect,
    stb,
    subprocess,
    tinygltf,
    tinyexr,
    tol,
    vma,
    vulkan,
]

if is_msvc
    merian_objs = static_library('merian-objs', [merian_src],
        cpp_args: ['-DVULKAN_HPP_STORAGE_SHARED_EXPORT'], override_options: no_lto,
        dependencies: merian_deps, include_directories: inc_dirs)
    merian_def = custom_target('merian-def',
        input: merian_objs, output: 'merian.def',
        command: [py, gen_def_py, '@OUTPUT@', '@INPUT@'])
    merian_lib = shared_library('merian',
        objects: merian_objs.extract_all_objects(recursive: false),
        vs_module_defs: merian_def, dependencies: merian_deps, install: true)
else
    merian_lib = shared_library('merian', [merian_src],
        dependencies: merian_deps, include_directories: inc_dirs, install: true)
endif
