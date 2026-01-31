#ifndef SnavelyReprojectionError_H
#define SnavelyReprojectionError_H
#include <iostream>
#include "ceres/ceres.h"
#include "rotation.h"

class SnavelyReprojectionError {
public:
    // 构造函数
    SnavelyReprojectionError(double observation_x, double observation_y) : 
    observed_x(observation_x), observed_y(observation_y) {}
    
    // 成员函数 —— 泛型编程
    template<typename T>
    bool operator()(const T *const camera, const T *const point, T *residuals) const {
        T prediction[2];
        CamProjectionWithDistortion(camera, point, prediction);
        // 计算误差
        residuals[0] = prediction[0] - T(observed_x);
        residuals[1] = prediction[1] - T(observed_y);
        return true;
    }

    // 成员函数 —— 泛型编程 —— 投影变换
    template<typename T>
    static inline bool CamProjectionWithDistortion (const T *camera, const T *point, T *prediction) {
        // 世界坐标 -> 相机坐标
        T p[3];
        AngleAxisRotatePoint(camera, point, p);
        p[0] += camera[3];
        p[1] += camera[4];
        p[2] += camera[5];

        // 相机坐标 -> 归一化坐标
        T xp = -p[0] / p[2];
        T yp = -p[1] / p[2];

        // 归一化坐标 -> 畸变后的归一化坐标
        T r_2 = xp * xp + yp * yp;
        const T &k1 = camera[7];
        const T &k2 = camera[8];
        T distortion = T(1.0) + k1 * r_2 + k2 * r_2 *r_2;
        xp *= distortion;
        yp *= distortion;

        // 畸变后的归一化坐标 -> 像素坐标
        const T &focal = camera[6];
        prediction[0] = xp * focal;
        prediction[1] = yp * focal;
        
        return true;
    }

    static ceres::CostFunction *Create(const double observed_x, const double observed_y) {
        return (new ceres::AutoDiffCostFunction<SnavelyReprojectionError, 2, 9, 3>(
            new SnavelyReprojectionError(observed_x, observed_y)));
    }

private:
    double observed_x;
    double observed_y;
};
#endif