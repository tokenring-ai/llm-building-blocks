// SPDX-License-Identifier: MIT
// A small Vulkan compute context for bindings: device, buffers, pipelines, timed runs. Only bindings use
// it. An implementation's shaders say in their own comments what they expect to be bound.
#pragma once
#include "plugin.h"

#include <functional>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

namespace lbb {
namespace vk {

inline void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string(what) + ": VkResult " + std::to_string(int(r)));
}

// The GPUs of this process, in the loader's order; software renderers are left out. The instance is made
// once and never destroyed: after some twenty instances in one process NVIDIA's driver is no longer
// listed, and every index would then mean another device.
struct Gpus {
    VkInstance instance = nullptr;
    std::vector<VkPhysicalDevice> devices;

    static const Gpus& get() {
        static const Gpus* all = new Gpus;
        return *all;
    }

private:
    Gpus() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return;
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(instance, &n, nullptr);
        std::vector<VkPhysicalDevice> found(n);
        if (n) vkEnumeratePhysicalDevices(instance, &n, found.data());
        for (VkPhysicalDevice d : found) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) devices.push_back(d);
        }
    }
};

// Number `index` of Gpus, with every feature it supports enabled (but for robust buffer access).
struct Device {
    VkInstance instance = nullptr;
    VkPhysicalDevice physical = nullptr;
    VkDevice device = nullptr;
    VkQueue queue = nullptr;
    VkCommandPool pool = nullptr;
    uint32_t family = 0;
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceSubgroupSizeControlProperties sizes{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopmat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};

    explicit Device(int index) {
        const Gpus& gpus = Gpus::get();
        if (!gpus.instance) throw Unavailable("no Vulkan 1.3");
        if (index < 0 || size_t(index) >= gpus.devices.size()) throw Unavailable("no Vulkan GPU " + std::to_string(index));
        instance = gpus.instance;
        physical = gpus.devices[index];
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &subgroup;
        subgroup.pNext = &sizes;
        vkGetPhysicalDeviceProperties2(physical, &p2);
        properties = p2.properties;
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);

        std::vector<const char*> extensions;
        if (has("VK_KHR_cooperative_matrix")) extensions.push_back("VK_KHR_cooperative_matrix");
        features.pNext = &v11;
        v11.pNext = &v12;
        v12.pNext = &v13;
        if (!extensions.empty()) v13.pNext = &coopmat;
        vkGetPhysicalDeviceFeatures2(physical, &features);
        features.features.robustBufferAccess = VK_FALSE;

        uint32_t nf = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &nf, nullptr);
        std::vector<VkQueueFamilyProperties> families(nf);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &nf, families.data());
        while (family < nf && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        const float priority = 1.f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &features;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = uint32_t(extensions.size());
        dci.ppEnabledExtensionNames = extensions.data();
        check(vkCreateDevice(physical, &dci, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &pci, nullptr, &pool), "vkCreateCommandPool");
    }
    Device(const Device&) = delete;
    ~Device() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
    }

    bool has(const char* extension) const {
        uint32_t n = 0;
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, nullptr);
        std::vector<VkExtensionProperties> all(n);
        vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, all.data());
        for (const auto& e : all)
            if (!std::strcmp(e.extensionName, extension)) return true;
        return false;
    }

    // Whether a Pipeline may ask for full subgroups of this size.
    bool takes_subgroup(uint32_t size) const {
        return v13.subgroupSizeControl && v13.computeFullSubgroups && (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
               sizes.minSubgroupSize <= size && size <= sizes.maxSubgroupSize;
    }

    // Records with `record`, submits, and waits for the end.
    void submit(const std::function<void(VkCommandBuffer)>& record) const {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb;
        check(vkAllocateCommandBuffers(device, &ai, &cb), "vkAllocateCommandBuffers");
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
        record(cb);
        check(vkEndCommandBuffer(cb), "vkEndCommandBuffer");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VkFence fence;
        check(vkCreateFence(device, &fi, nullptr, &fence), "vkCreateFence");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VkResult r = vkQueueSubmit(queue, 1, &si, fence);
        if (r == VK_SUCCESS) r = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        vkDestroyFence(device, fence, nullptr);
        vkFreeCommandBuffers(device, pool, 1, &cb);
        check(r, "submit");
    }
};

// Everything written so far is visible to what follows. Belongs between dispatches that depend on each other.
inline void barrier(VkCommandBuffer cb) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    const auto stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(cb, stages, stages, 0, 1, &b, 0, nullptr, 0, nullptr);
}

// A storage buffer in device memory, with a buffer device address if the device has them.
struct Buffer {
    const Device* d = nullptr;
    VkBuffer buffer = nullptr;
    VkDeviceMemory mem = nullptr;
    size_t bytes = 0;
    VkDeviceAddress address = 0;

    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() { release(); }
    void release() {
        if (buffer) vkDestroyBuffer(d->device, buffer, nullptr);
        if (mem) vkFreeMemory(d->device, mem, nullptr);
        buffer = nullptr;
        mem = nullptr;
    }

    // Filled with 0xff bytes (NaN), so an output that is never written cannot pass.
    void alloc(const Device& dev, size_t n) {
        create(dev, n, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        d->submit([&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, buffer, 0, VK_WHOLE_SIZE, 0xffffffffu); });
    }
    void load(const Device& dev, const void* host, size_t n) {
        alloc(dev, n);
        Buffer staging;
        staging.create(dev, n, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        staging.map([&](void* p) { std::memcpy(p, host, n); });
        copy(staging.buffer, buffer);
    }
    void read(void* host, size_t n) const {
        Buffer staging;
        staging.create(*d, bytes, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        copy(buffer, staging.buffer);
        staging.map([&](void* p) { std::memcpy(host, p, n); });
    }

private:
    void create(const Device& dev, size_t n, VkMemoryPropertyFlags want) {
        release();
        d = &dev;
        bytes = (n + 3) / 4 * 4;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (dev.v12.bufferDeviceAddress) bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        check(vkCreateBuffer(dev.device, &bi, nullptr, &buffer), "vkCreateBuffer");
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev.device, buffer, &mr);
        uint32_t type = 0;
        while (type < dev.memory.memoryTypeCount &&
               (!(mr.memoryTypeBits >> type & 1) || (dev.memory.memoryTypes[type].propertyFlags & want) != want))
            ++type;
        if (type == dev.memory.memoryTypeCount) throw std::runtime_error("no memory type for a buffer");
        VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.pNext = dev.v12.bufferDeviceAddress ? &fi : nullptr;
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = type;
        check(vkAllocateMemory(dev.device, &ai, nullptr, &mem), "vkAllocateMemory");
        check(vkBindBufferMemory(dev.device, buffer, mem, 0), "vkBindBufferMemory");
        if (dev.v12.bufferDeviceAddress) {
            VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
            info.buffer = buffer;
            address = vkGetBufferDeviceAddress(dev.device, &info);
        }
    }
    void map(const std::function<void(void*)>& f) {
        void* p;
        check(vkMapMemory(d->device, mem, 0, VK_WHOLE_SIZE, 0, &p), "vkMapMemory");
        f(p);
        vkUnmapMemory(d->device, mem);
    }
    void copy(VkBuffer from, VkBuffer to) const {
        d->submit([&](VkCommandBuffer cb) {
            VkBufferCopy region{0, 0, bytes};
            vkCmdCopyBuffer(cb, from, to, 1, &region);
        });
    }
};

// A compute pipeline (entry point "main") with `buffers` bound as storage buffers 0, 1, ... of set 0.
struct Pipeline {
    const Device& d;
    VkShaderModule module = nullptr;
    VkDescriptorSetLayout set_layout = nullptr;
    VkPipelineLayout layout = nullptr;
    VkPipeline pipeline = nullptr;
    VkDescriptorPool pool = nullptr;
    VkDescriptorSet set = nullptr;

    // `constants`: specialization constants 0, 1, ... `subgroup_size`: 0 for the driver's choice.
    Pipeline(const Device& dev, const uint32_t* code, size_t bytes, const std::vector<const Buffer*>& buffers,
             uint32_t push_bytes, const std::vector<uint32_t>& constants = {}, uint32_t subgroup_size = 0)
        : d(dev) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = code;
        check(vkCreateShaderModule(d.device, &mi, nullptr, &module), "vkCreateShaderModule");
        const uint32_t n = uint32_t(buffers.size());
        std::vector<VkDescriptorSetLayoutBinding> bindings(n);
        for (uint32_t i = 0; i < n; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = n;
        li.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(d.device, &li, nullptr, &set_layout), "vkCreateDescriptorSetLayout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &set_layout;
        pli.pushConstantRangeCount = push_bytes ? 1 : 0;
        pli.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(d.device, &pli, nullptr, &layout), "vkCreatePipelineLayout");

        std::vector<VkSpecializationMapEntry> entries(constants.size());
        for (uint32_t i = 0; i < entries.size(); ++i) entries[i] = {i, i * 4, 4};
        VkSpecializationInfo spec{uint32_t(entries.size()), entries.data(), constants.size() * 4, constants.data()};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        size.requiredSubgroupSize = subgroup_size;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.pNext = subgroup_size ? &size : nullptr;
        ci.stage.flags = subgroup_size && d.v13.computeFullSubgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.stage.pSpecializationInfo = &spec;
        ci.layout = layout;
        check(vkCreateComputePipelines(d.device, nullptr, 1, &ci, nullptr, &pipeline), "vkCreateComputePipelines");

        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n ? n : 1};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 1;
        dpi.poolSizeCount = 1;
        dpi.pPoolSizes = &ps;
        check(vkCreateDescriptorPool(d.device, &dpi, nullptr, &pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dsi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsi.descriptorPool = pool;
        dsi.descriptorSetCount = 1;
        dsi.pSetLayouts = &set_layout;
        check(vkAllocateDescriptorSets(d.device, &dsi, &set), "vkAllocateDescriptorSets");
        for (uint32_t i = 0; i < n; ++i) {
            VkDescriptorBufferInfo b{buffers[i]->buffer, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set;
            w.dstBinding = i;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w.pBufferInfo = &b;
            vkUpdateDescriptorSets(d.device, 1, &w, 0, nullptr);
        }
    }
    Pipeline(const Pipeline&) = delete;
    ~Pipeline() {
        vkDestroyDescriptorPool(d.device, pool, nullptr);
        vkDestroyPipeline(d.device, pipeline, nullptr);
        vkDestroyPipelineLayout(d.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(d.device, set_layout, nullptr);
        vkDestroyShaderModule(d.device, module, nullptr);
    }

    void dispatch(VkCommandBuffer cb, const void* push, uint32_t push_bytes, uint32_t x, uint32_t y = 1, uint32_t z = 1) const {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        if (push_bytes) vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
        vkCmdDispatch(cb, x, y, z);
    }
    // The workgroups are three words at byte `at` of `counts`, which an earlier dispatch may have written.
    void dispatch_indirect(VkCommandBuffer cb, const void* push, uint32_t push_bytes, const Buffer& counts, uint32_t at) const {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        if (push_bytes) vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
        vkCmdDispatchIndirect(cb, counts.buffer, at);
    }
};

// lbb_run: `once` records one call, barriers between its own dispatches included. The calls of a run are
// recorded into command buffers of at most 256, each call after the one before it has finished.
inline void run(const Device& d, int reps, const std::function<void(VkCommandBuffer)>& once) {
    while (reps > 0) {
        const int n = reps < 256 ? reps : 256;
        d.submit([&](VkCommandBuffer cb) {
            for (int i = 0; i < n; ++i) {
                once(cb);
                barrier(cb);
            }
        });
        reps -= n;
    }
}

// lbb_hardware of every Vulkan binding.
inline int hardware(int index, char* text, size_t n) {
    return guard(text, n, [&] {
        Device d(index);
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p.pNext = &driver;
        vkGetPhysicalDeviceProperties2(d.physical, &p);
        std::snprintf(text, n, "%s\t%s %s", d.properties.deviceName, driver.driverName, driver.driverInfo);
    });
}

}  // namespace vk
}  // namespace lbb
