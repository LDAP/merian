merian_graph_src += files(
    'denox.cpp',
    'denox_compiler.cpp',
    'denox_dispatch.cpp',
    'denox_inputs.cpp',
    'denox_network.cpp',
    'dnx_model.cpp',
    'onnx.cpp',
)
if denox_enabled
    merian_graph_src += custom_target('dnx_generated',
        input: 'dnx.fbs', output: 'dnx_generated.h',
        command: [flatc, '--cpp', '--no-emit-min-max-enum-values', '-o', '@OUTDIR@', '@INPUT@'])
endif
