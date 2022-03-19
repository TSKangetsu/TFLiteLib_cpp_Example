#include <mutex>
#include <math.h>
#include <thread>
#include <string>
#include <unistd.h>
#include <iomanip>
#include <math.h>
#include <thread>
#include <bitset>
#include <csignal>
#include <iostream>
#include <iostream>
#include <opencv2/opencv.hpp>
#include "net_ssdLiteFaceImp.hpp"

int main(int agrc, char **agrv)
{
    ssdNetOptions options;
    ssdNetFaceLiteInf ssdInf("../platform/face_detection_short_range.tflite", options);

    cv::Mat data = cv::imread("../platform/sb.jpg");
    cv::Mat dataRaw = data.clone();
    cv::cvtColor(data, data, cv::COLOR_BGR2RGB);
    cv::resize(data, data, cv::Size(ssdInf.modelRequire_Width, ssdInf.modelRequire_Height));

    auto infData = ssdInf.pushAndInvoking(data.data, 0.8);
    std::cout << " timeUsed: " << infData.timeUsedMs << " ms\n";

    std::cout << " Detected : ";
    for (auto datas : infData.scores)
    {
        std::cout << (int)(datas * 100.f) << " ";
    }
    std::cout << "\n";

    cv::cvtColor(data, data, cv::COLOR_RGB2BGR);

    for (auto datas : infData.positionBox)
    {
        float xmin = std::get<0>(datas) * (float)dataRaw.cols;
        float ymin = std::get<1>(datas) * (float)dataRaw.rows;
        float xmax = std::get<2>(datas) * (float)dataRaw.cols;
        float ymax = std::get<3>(datas) * (float)dataRaw.rows;
        cv::rectangle(dataRaw, cv::Rect(xmin, ymin, (xmax - xmin), (ymax - ymin)), cv::Scalar(255, 0, 0), 1);
        std::cout << " Position: " << xmin << " " << ymin << " " << xmax << " " << ymax << "\n";
    }

    cv::imwrite("../platform/sbx.png", dataRaw);
}
