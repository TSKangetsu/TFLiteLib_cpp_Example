#pragma once

#include "tensorflow/lite/model.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/optional_debug_tools.h"

struct ssdNetDetectData
{
    int timeUsedMs;
    std::vector<float> scores;
    std::vector<std::tuple<float, float, float, float>> positionBox;
};

// SSD_OPTIONS_SHORT = {
//     'num_layers': 4,
//     'input_size_height': 128,
//     'input_size_width': 128,
//     'anchor_offset_x': 0.5,
//     'anchor_offset_y': 0.5,
//     'strides': [8, 16, 16, 16],
//     'interpolated_scale_aspect_ratio': 1.0
// }

struct ssdNetOptions
{
    int layersCount = 4;
    int input_size_height = 128;
    int input_size_width = 128;
    float anchor_offset_x = 0.5;
    float anchor_offset_y = 0.5;
    std::vector<int> strides = {8, 16, 16, 16};
    float interpolated_scale_aspect_ratio = 1.0;
};

class ssdNetFaceLiteInf
{
public:
    int modelRequire_Width = -1;
    int modelRequire_Height = -1;
    int modelRequire_Channel = -1;

    ssdNetFaceLiteInf() : startUpTime(GetTimestamp()){};

    ssdNetFaceLiteInf(const char *fileName, ssdNetOptions options) : startUpTime(GetTimestamp())
    {
        SSD_Anchor_caculate(options);

        model = tflite::FlatBufferModel::BuildFromFile(fileName);

        interpreter.reset();
        tflite::ops::builtin::BuiltinOpResolver resolver;
        tflite::InterpreterBuilder builder(*model, resolver);
        builder(&interpreter);
        interpreter->AllocateTensors();

        TfLiteIntArray *dims = interpreter->tensor(interpreter->inputs()[0])->dims;
        modelRequire_Height = dims->data[1];
        modelRequire_Width = dims->data[2];
        modelRequire_Channel = dims->data[3];
    };

    ssdNetFaceLiteInf(const char *buffer, size_t buffer_size, ssdNetOptions options) : startUpTime(GetTimestamp())
    {
        SSD_Anchor_caculate(options);

        buffer_size = bufferSize;
        if (bufferSize > 0)
        {
            targetModel.reset(new char[bufferSize]);
            std::copy(buffer, buffer + bufferSize, targetModel.get());
            model = tflite::FlatBufferModel::BuildFromBuffer((const char *)targetModel.get(), bufferSize);

            interpreter.reset();
            tflite::ops::builtin::BuiltinOpResolver resolver;
            tflite::InterpreterBuilder builder(*model, resolver);
            builder(&interpreter);
            interpreter->AllocateTensors();

            TfLiteIntArray *dims = interpreter->tensor(interpreter->inputs()[0])->dims;
            modelRequire_Height = dims->data[1];
            modelRequire_Width = dims->data[2];
            modelRequire_Channel = dims->data[3];
            bufferMapper = interpreter->typed_input_tensor<float>(0);
        }
    };

    ssdNetDetectData pushAndInvoking(unsigned char *data, float score_Filter)
    {
        ssdNetDetectData outData;
        bufferMapper = interpreter->typed_input_tensor<float>(0);
        for (size_t i = 0; i < modelRequire_Width * modelRequire_Height * modelRequire_Channel; i++)
        {
            bufferMapper[i] = ((float)data[i] - 127.5) / 127.5;
        }

        int startIn = GetTimestamp() - startUpTime;
        interpreter->Invoke();
        int startOut = GetTimestamp() - startUpTime;
        outData.timeUsedMs = (startOut - startIn) / 1000.f;
        //
        TfLiteTensor *inputRawBBox = interpreter->output_tensor(0);
        TfLiteTensor *inputRawScores = interpreter->output_tensor(1);

        int Bboxsize = inputRawBBox->dims->data[1];
        int BboxsizeSub = inputRawBBox->dims->data[2];

        int Scoresize = inputRawScores->dims->data[1];
        int ScoresizeSub = inputRawScores->dims->data[2];
        //
        float *inputRawBBoxf = (float *)inputRawBBox->data.data;
        float *inputRawScoresf = (float *)inputRawScores->data.data;
        for (size_t i = 0; i < Scoresize; i++)
        {
            inputRawScoresf[i] = inputRawScoresf[i] > 80.f ? 80.f : inputRawScoresf[i];
            inputRawScoresf[i] = inputRawScoresf[i] < -80.f ? -80.f : inputRawScoresf[i];

            float scores = 1.f / (1.f + (pow(2.71828183, -inputRawScoresf[i])));

            if (scores > score_Filter)
            {
                outData.scores.push_back(scores);
                //TODO: Get BBoxRaw from tensor
                float BboxTmp[BboxsizeSub] = {};
                for (size_t x = 0; x < BboxsizeSub; x++)
                {
                    BboxTmp[x] = (inputRawBBoxf[(i * BboxsizeSub) + x] / modelRequire_Height);
                }
                float center_x, center_y;
                center_x = BboxTmp[0] + std::get<0>(SSD_anchors[i]);
                center_y = BboxTmp[1] + std::get<1>(SSD_anchors[i]);
                //
                float half_x, half_y;
                half_x = BboxTmp[2] / 2.f;
                half_y = BboxTmp[3] / 2.f;
                //
                float xmin, ymin;
                xmin = center_x - half_x;
                ymin = center_y - half_y;
                float xmax, ymax;
                xmax = center_x + half_x;
                ymax = center_y + half_y;
                outData.positionBox.push_back(std::make_tuple(xmin, ymin, xmax, ymax));
            }
        }
        //
        return outData;
    };

private:
    int startUpTime = -1;

    int bufferSize = -1;
    float *bufferMapper;
    std::unique_ptr<char> targetModel;
    std::unique_ptr<tflite::FlatBufferModel> model;
    std::unique_ptr<tflite::Interpreter> interpreter;
    std::vector<std::tuple<float, float>> SSD_anchors = {};

    void SSD_Anchor_caculate(ssdNetOptions options)
    {
        int layer_id = 0;
        auto num_layers = options.layersCount;
        auto strides = options.strides;
        if (strides.size() == num_layers)
        {
            auto input_height = options.input_size_height;
            auto input_width = options.input_size_width;
            auto anchor_offset_x = options.anchor_offset_x;
            auto anchor_offset_y = options.anchor_offset_y;
            auto interpolated_scale_aspect_ratio = options.interpolated_scale_aspect_ratio;

            while (layer_id < num_layers)
            {
                auto last_same_stride_layer = layer_id;
                auto repeats = 0;
                while (last_same_stride_layer < num_layers &&
                       strides[last_same_stride_layer] == strides[layer_id])
                {
                    last_same_stride_layer += 1;
                    repeats += interpolated_scale_aspect_ratio == 1.0 ? 2 : 1;
                    auto stride = strides[layer_id];
                    auto feature_map_height = input_height / stride;
                    auto feature_map_width = input_width / stride;
                    for (int y = 0; y < feature_map_height; y++)
                    {
                        auto y_center = (y + anchor_offset_y) / feature_map_height;
                        for (int x = 0; x < feature_map_width; x++)
                        {
                            auto x_center = (x + anchor_offset_x) / feature_map_width;
                            for (int c = 0; c < repeats; c++)
                            {
                                SSD_anchors.push_back(std::make_tuple(x_center, y_center));
                            }
                        }
                    }
                    layer_id = last_same_stride_layer;
                }
            }
        }
    };

    static int GetTimestamp()
    {
        struct timespec tv;
        clock_gettime(CLOCK_MONOTONIC, &tv);
        return (((tv.tv_sec * (uint64_t)1000000 + (tv.tv_nsec / 1000))));
    };
};

class net_effLiteNorImp
{
public:
    int modelRequire_Width = -1;
    int modelRequire_Height = -1;
    int modelRequire_Channel = -1;

    net_effLiteNorImp() : startUpTime(GetTimestamp()){};

    net_effLiteNorImp(const char *fileName) : startUpTime(GetTimestamp())
    {
        model = tflite::FlatBufferModel::BuildFromFile(fileName);

        interpreter.reset();
        tflite::ops::builtin::BuiltinOpResolver resolver;
        tflite::InterpreterBuilder builder(*model, resolver);
        builder(&interpreter);
        interpreter->AllocateTensors();

        TfLiteIntArray *dims = interpreter->tensor(interpreter->inputs()[0])->dims;
        modelRequire_Height = dims->data[1];
        modelRequire_Width = dims->data[2];
        modelRequire_Channel = dims->data[3];
    };

    net_effLiteNorImp(const char *buffer, size_t buffer_size) : startUpTime(GetTimestamp())
    {
        buffer_size = bufferSize;
        if (bufferSize > 0)
        {
            targetModel.reset(new char[bufferSize]);
            std::copy(buffer, buffer + bufferSize, targetModel.get());
            model = tflite::FlatBufferModel::BuildFromBuffer((const char *)targetModel.get(), bufferSize);

            interpreter.reset();
            tflite::ops::builtin::BuiltinOpResolver resolver;
            tflite::InterpreterBuilder builder(*model, resolver);
            builder(&interpreter);
            interpreter->AllocateTensors();

            TfLiteIntArray *dims = interpreter->tensor(interpreter->inputs()[0])->dims;
            modelRequire_Height = dims->data[1];
            modelRequire_Width = dims->data[2];
            modelRequire_Channel = dims->data[3];
            bufferMapper = interpreter->typed_input_tensor<float>(0);
        }
    };

    ssdNetDetectData pushAndInvoking(int *data, float score_Filter)
    {
        ssdNetDetectData outData;
        bufferMapper = interpreter->typed_input_tensor<float>(0);
        for (size_t i = 0; i < modelRequire_Width * modelRequire_Height * modelRequire_Channel; i++)
        {
            bufferMapper[i] = ((float)data[i] - 127.5) / 127.5;
        }

        int startIn = GetTimestamp() - startUpTime;
        interpreter->Invoke();
        int startOut = GetTimestamp() - startUpTime;
        outData.timeUsedMs = (startOut - startIn) / 1000.f;
        //
        TfLiteTensor *inputRawBBox = interpreter->output_tensor(0);
        TfLiteTensor *inputRawScores = interpreter->output_tensor(1);
        // for (size_t i = 0; i < Scoresize; i++)
        // {
        // }
        //
        return outData;
    };

private:
    int startUpTime = -1;

    int bufferSize = -1;
    float *bufferMapper;
    std::unique_ptr<char> targetModel;
    std::unique_ptr<tflite::FlatBufferModel> model;
    std::unique_ptr<tflite::Interpreter> interpreter;

    static int GetTimestamp()
    {
        struct timespec tv;
        clock_gettime(CLOCK_MONOTONIC, &tv);
        return (((tv.tv_sec * (uint64_t)1000000 + (tv.tv_nsec / 1000))));
    };
};