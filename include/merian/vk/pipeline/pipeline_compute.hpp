#pragma once

#include "merian/shader/entry_point.hpp"
#include "merian/vk/pipeline/pipeline.hpp"

namespace merian {

class ComputePipeline : public Pipeline {
  private:
    ComputePipeline(const PipelineLayoutHandle& pipeline_layout,
                    const VulkanEntryPointHandle& entry_point,
                    const vk::PipelineCreateFlags flags = {},
                    const PipelineHandle& base_pipeline = {},
                    const void* pNext = nullptr,
                    const uint32_t subgroup_size = 0)
        : Pipeline(pipeline_layout->get_context(),
                   pipeline_layout,
                   capture_statistics(pipeline_layout->get_context(), flags)),
          entry_point(entry_point), base_pipeline(base_pipeline) {

        assert(entry_point->get_stage() == vk::ShaderStageFlagBits::eCompute);

        SPDLOG_DEBUG("create ComputePipeline ({})", fmt::ptr(this));

        vk::PipelineShaderStageCreateInfo stage =
            entry_point->get_shader_stage_create_info(context);
        const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo required_subgroup_size{
            subgroup_size};
        if (subgroup_size != 0) {
            [[maybe_unused]] const vk::PhysicalDeviceSubgroupSizeControlFeatures& features =
                context->get_device()->get_enabled_features().get_subgroup_size_control_features();
            assert(features.subgroupSizeControl == VK_TRUE);
            assert(features.computeFullSubgroups == VK_TRUE);
            stage.flags |= vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroups;
            stage.pNext = &required_subgroup_size;
        }

        const vk::ComputePipelineCreateInfo info{
            this->flags,
            stage,
            *pipeline_layout,
            base_pipeline ? base_pipeline->get_pipeline() : nullptr,
            0,
            pNext,
        };
        // Hm. This is a bug in the API there should not be .value
        pipeline = context->get_device()
                       ->get_device()
                       .createComputePipeline(context->get_device()->get_pipeline_cache(), info)
                       .value;
        log_statistics(entry_point->get_name());
    }

  public:
    ~ComputePipeline() {
        SPDLOG_DEBUG("destroy ComputePipeline ({})", fmt::ptr(this));
        context->get_device()->get_device().destroyPipeline(pipeline);
    }

    // ---------------------------------------------------------------------------

    // With a subgroup_size the pipeline runs full subgroups of that size, else the driver chooses.
    // Requires the features subgroupSizeControl and computeFullSubgroups.
    static PipelineHandle create(const PipelineLayoutHandle& pipeline_layout,
                                 const VulkanEntryPointHandle& entry_point,
                                 const vk::PipelineCreateFlags flags = {},
                                 const PipelineHandle& base_pipeline = {},
                                 const void* pNext = nullptr,
                                 const uint32_t subgroup_size = 0) {
        return PipelineHandle(new ComputePipeline(pipeline_layout, entry_point, flags,
                                                  base_pipeline, pNext, subgroup_size));
    }

    // shortcurt for create(..., entry_point.specialize(spec_info),...)
    static PipelineHandle create(const PipelineLayoutHandle& pipeline_layout,
                                 const EntryPointHandle& unspecialized_entry_point,
                                 const SpecializationInfoHandle& specialization_info,
                                 const vk::PipelineCreateFlags flags = {},
                                 const PipelineHandle& base_pipeline = {},
                                 const void* pNext = nullptr) {
        return PipelineHandle(new ComputePipeline(
            pipeline_layout, unspecialized_entry_point->specialize(specialization_info), flags,
            base_pipeline, pNext));
    }

    // Overrides
    // ---------------------------------------------------------------------------

    vk::PipelineBindPoint get_pipeline_bind_point() const override {
        return vk::PipelineBindPoint::eCompute;
    }

    vk::PipelineStageFlags get_pipeline_stage_flags() const override {
        return vk::PipelineStageFlagBits::eComputeShader;
    }

    vk::PipelineStageFlags2 get_pipeline_stage_flags2() const override {
        return vk::PipelineStageFlagBits2::eComputeShader;
    }

    // ---------------------------------------------------------------------------

    const EntryPointHandle& get_entry_point() const {
        return entry_point;
    }

  private:
    const EntryPointHandle entry_point;
    const std::shared_ptr<Pipeline> base_pipeline;
};

} // namespace merian
