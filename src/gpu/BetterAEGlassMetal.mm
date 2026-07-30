#include "BetterAEGlassGpu.h"
#include "BetterAEGlassGpuShared.h"
#include "BetterAEGlassMetalKernel.h"

#include "AEFX_SuiteHelper.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>

namespace {

constexpr A_long kSourceCheckoutId = 1;
constexpr A_long kBackdropCheckoutId = 2;

struct MetalDeviceData {
    id<MTLComputePipelineState> pipeline;
};

int worldOriginX(const PF_EffectWorld* world, const PF_LRect&) {
    return world->origin_x;
}

int worldOriginY(const PF_EffectWorld* world, const PF_LRect&) {
    return world->origin_y;
}

PF_Err errorFromNSError(NSError* error) {
    return error ? PF_Err_INTERNAL_STRUCT_DAMAGED : PF_Err_NONE;
}

}  // namespace

PF_Err GlassGPUDeviceSetup(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_GPUDeviceSetupExtra* extra) {
    if (extra->input->what_gpu != PF_GPU_Framework_METAL) {
        return PF_Err_NONE;
    }

    @autoreleasepool {
        PF_Err err = PF_Err_NONE;
        AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
            in_data,
            kPFGPUDeviceSuite,
            kPFGPUDeviceSuiteVersion1,
            out_data);
        AEFX_SuiteScoper<PF_HandleSuite1> handle_suite(
            in_data,
            kPFHandleSuite,
            kPFHandleSuiteVersion1,
            out_data);

        PF_GPUDeviceInfo device_info;
        AEFX_CLR_STRUCT(device_info);
        ERR(gpu_suite->GetDeviceInfo(
            in_data->effect_ref, extra->input->device_index, &device_info));

        id<MTLDevice> device = (id<MTLDevice>)device_info.devicePV;
        NSString* source = [NSString
            stringWithUTF8String:kBetterAEGlassMetalSource];
        NSError* compile_error = nil;
        id<MTLLibrary> library = [device
            newLibraryWithSource:source
            options:nil
            error:&compile_error];
        if (!library) {
            return errorFromNSError(compile_error);
        }

        id<MTLFunction> function =
            [library newFunctionWithName:@"BetterAEGlassKernel"];
        if (!function) {
            [library release];
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
        }

        NSError* pipeline_error = nil;
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function
                                                   error:&pipeline_error];
        [function release];
        [library release];
        if (!pipeline) {
            return errorFromNSError(pipeline_error);
        }

        PF_Handle data_handle =
            handle_suite->host_new_handle(sizeof(MetalDeviceData));
        if (!data_handle) {
            [pipeline release];
            return PF_Err_OUT_OF_MEMORY;
        }
        auto* data = reinterpret_cast<MetalDeviceData*>(*data_handle);
        data->pipeline = pipeline;
        extra->output->gpu_data = data_handle;
        out_data->out_flags2 |= PF_OutFlag2_SUPPORTS_GPU_RENDER_F32;
        return err;
    }
}

PF_Err GlassGPUDeviceSetdown(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_GPUDeviceSetdownExtra* extra) {
    if (extra->input->what_gpu != PF_GPU_Framework_METAL ||
        !extra->input->gpu_data) {
        return PF_Err_NONE;
    }
    @autoreleasepool {
        AEFX_SuiteScoper<PF_HandleSuite1> handle_suite(
            in_data,
            kPFHandleSuite,
            kPFHandleSuiteVersion1,
            out_data);
        PF_Handle data_handle = (PF_Handle)extra->input->gpu_data;
        auto* data = reinterpret_cast<MetalDeviceData*>(*data_handle);
        [data->pipeline release];
        data->pipeline = nil;
        handle_suite->host_dispose_handle(data_handle);
    }
    return PF_Err_NONE;
}

PF_Err GlassSmartRenderGPU(
    PF_InData* in_data,
    PF_OutData* out_data,
    PF_SmartRenderExtra* extra) {
    if (extra->input->what_gpu != PF_GPU_Framework_METAL) {
        return PF_Err_UNRECOGNIZED_PARAM_TYPE;
    }

    @autoreleasepool {
        PF_Err err = PF_Err_NONE;
        PF_Err err2 = PF_Err_NONE;
        PF_EffectWorld* source_world = nullptr;
        PF_EffectWorld* backdrop_world = nullptr;
        PF_EffectWorld* output_world = nullptr;
        const auto* render_params =
            static_cast<const GlassRenderParams*>(extra->input->pre_render_data);
        if (!render_params || !extra->input->gpu_data) {
            return PF_Err_INTERNAL_STRUCT_DAMAGED;
        }

        ERR(extra->cb->checkout_layer_pixels(
            in_data->effect_ref, kSourceCheckoutId, &source_world));
        ERR(extra->cb->checkout_layer_pixels(
            in_data->effect_ref, kBackdropCheckoutId, &backdrop_world));
        ERR(extra->cb->checkout_output(in_data->effect_ref, &output_world));

        AEFX_SuiteScoper<PF_WorldSuite2> world_suite(
            in_data,
            kPFWorldSuite,
            kPFWorldSuiteVersion2,
            out_data);
        PF_PixelFormat format = PF_PixelFormat_INVALID;
        if (!err) {
            ERR(world_suite->PF_GetPixelFormat(output_world, &format));
        }
        if (!err && format != PF_PixelFormat_GPU_BGRA128) {
            err = PF_Err_UNRECOGNIZED_PARAM_TYPE;
        }

        AEFX_SuiteScoper<PF_GPUDeviceSuite1> gpu_suite(
            in_data,
            kPFGPUDeviceSuite,
            kPFGPUDeviceSuiteVersion1,
            out_data);
        PF_GPUDeviceInfo device_info;
        AEFX_CLR_STRUCT(device_info);
        if (!err) {
            ERR(gpu_suite->GetDeviceInfo(
                in_data->effect_ref,
                extra->input->device_index,
                &device_info));
        }

        void* source_memory = nullptr;
        void* backdrop_memory = nullptr;
        void* output_memory = nullptr;
        if (!err) {
            ERR(gpu_suite->GetGPUWorldData(
                in_data->effect_ref, source_world, &source_memory));
            ERR(gpu_suite->GetGPUWorldData(
                in_data->effect_ref, backdrop_world, &backdrop_memory));
            ERR(gpu_suite->GetGPUWorldData(
                in_data->effect_ref, output_world, &output_memory));
        }

        if (!err) {
            GlassGpuParams p{};
            p.refraction = render_params->refraction;
            p.depth = render_params->depth;
            p.magnify = render_params->magnify;
            p.effect_scale = render_params->effect_scale;
            p.rim_scale = render_params->rim_scale;
            p.light_angle_radians = render_params->light_angle_radians;
            p.light_intensity = render_params->light_intensity;
            p.edge_light = render_params->edge_light;
            p.edge_softness = render_params->edge_softness;
            p.frost = render_params->frost;
            p.frost_radius = render_params->frost_radius;
            p.dispersion = render_params->dispersion;
            p.tint = render_params->tint;
            p.saturation = render_params->saturation;
            p.mix = render_params->mix;
            p.opacity = render_params->opacity;

            p.source_width = source_world->width;
            p.source_height = source_world->height;
            p.source_pitch = source_world->rowbytes / 16;
            p.source_origin_x = worldOriginX(source_world, render_params->source_rect);
            p.source_origin_y = worldOriginY(source_world, render_params->source_rect);
            p.backdrop_width = backdrop_world->width;
            p.backdrop_height = backdrop_world->height;
            p.backdrop_pitch = backdrop_world->rowbytes / 16;
            p.backdrop_origin_x =
                worldOriginX(backdrop_world, render_params->backdrop_rect);
            p.backdrop_origin_y =
                worldOriginY(backdrop_world, render_params->backdrop_rect);
            p.output_width = output_world->width;
            p.output_height = output_world->height;
            p.output_pitch = output_world->rowbytes / 16;
            p.output_origin_x = worldOriginX(output_world, render_params->output_rect);
            p.output_origin_y = worldOriginY(output_world, render_params->output_rect);
            p.shape_center_x =
                0.5f * (render_params->shape_rect.left + render_params->shape_rect.right);
            p.shape_center_y =
                0.5f * (render_params->shape_rect.top + render_params->shape_rect.bottom);
            p.shape_half_width = std::max(
                1.0f,
                0.5f * float(
                    render_params->shape_rect.right - render_params->shape_rect.left));
            p.shape_half_height = std::max(
                1.0f,
                0.5f * float(
                    render_params->shape_rect.bottom - render_params->shape_rect.top));

            id<MTLDevice> device = (id<MTLDevice>)device_info.devicePV;
            id<MTLCommandQueue> queue =
                (id<MTLCommandQueue>)device_info.command_queuePV;
            id<MTLBuffer> parameter_buffer =
                [device newBufferWithBytes:&p
                                    length:sizeof(p)
                                   options:MTLResourceStorageModeManaged];
            id<MTLCommandBuffer> command_buffer = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder =
                [command_buffer computeCommandEncoder];
            PF_Handle data_handle = (PF_Handle)extra->input->gpu_data;
            auto* data = reinterpret_cast<MetalDeviceData*>(*data_handle);

            [encoder setComputePipelineState:data->pipeline];
            [encoder setBuffer:(id<MTLBuffer>)source_memory offset:0 atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)backdrop_memory offset:0 atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)output_memory offset:0 atIndex:2];
            [encoder setBuffer:parameter_buffer offset:0 atIndex:3];

            const NSUInteger width = data->pipeline.threadExecutionWidth;
            const NSUInteger height = std::max<NSUInteger>(
                1, std::min<NSUInteger>(
                    16, data->pipeline.maxTotalThreadsPerThreadgroup / width));
            const MTLSize threads = MTLSizeMake(width, height, 1);
            const MTLSize groups = MTLSizeMake(
                (p.output_width + width - 1) / width,
                (p.output_height + height - 1) / height,
                1);
            [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
            [encoder endEncoding];
            [command_buffer commit];
            [parameter_buffer release];
        }

        ERR2(extra->cb->checkin_layer_pixels(
            in_data->effect_ref, kBackdropCheckoutId));
        ERR2(extra->cb->checkin_layer_pixels(
            in_data->effect_ref, kSourceCheckoutId));
        return err;
    }
}
