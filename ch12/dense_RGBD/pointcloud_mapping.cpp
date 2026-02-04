#include <iostream>
#include <fstream>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>

#include <Eigen/Geometry>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/filters/statistical_outlier_removal.h>

#include <boost/format.hpp>

using namespace std;

int main (int argc, char **argv) {
    // 初始化
    vector<cv::Mat> colorImgs, depthImgs;
    vector<Eigen::Isometry3d> poses;
    // 读位姿态文件 ./data/pose.txt
    fstream fin("./data/pose.txt");
    if (!fin) {
        cerr << "cannot find pose file" << endl;
        return -1;
    }
    // 读 colorImgs depthImgs poses
    for (int i = 0; i < 5; i++) {
        boost::format fmt("./data/%s/%d.%s");
        cv::Mat color_img = cv::imread((fmt % "color" % (i + 1) % "png").str());
        cv::Mat depth_img = cv::imread((fmt % "depth" % (i + 1) % "png").str(), -1);
        colorImgs.push_back(color_img);
        depthImgs.push_back(depth_img);

        double data[7];
        // x, y, z, q_x, q_y, q_z, q_w
        for (int j = 0; j < 7; j++) {
            fin >> data[j]; 
        }
        // q_w, q_x, q_y, q_z
        Eigen::Quaterniond q(data[6], data[3], data[4], data[5]);
        Eigen::Isometry3d T(q);
        T.pretranslate(Eigen::Vector3d(data[0], data[1], data[2]));
        poses.push_back(T);
    }

    // 相机内参
    double cx = 319.5;
    double cy = 239.5;
    double fx = 481.2;
    double fy = -480.0;
    double depthScale = 5000.0;

    cout << "loading ..." << endl;
    
    // 定义点云格式 -> XYZRGB
    typedef pcl::PointXYZRGB PointT;
    typedef pcl::PointCloud<PointT> PointCloud;

    // 新建点云
    // 新建整体点云
    PointCloud::Ptr PointCloud_total(new PointCloud);
    for (int i = 0; i < 5; i++) {
        PointCloud::Ptr PointCloud_curr(new PointCloud);
        
        cout << "loading every images to pointcloud ..." << endl;
        cv::Mat color_img = colorImgs[i];
        cv::Mat depth_img = depthImgs[i];
        Eigen::Isometry3d T = poses[i];
        for (int v = 0; v < color_img.rows; v++)
        for (int u = 0; u < color_img.cols; u++) {
            unsigned int depth = depth_img.ptr<unsigned short>(v)[u];
            if (depth == 0) continue;
            Eigen::Vector3d point_cam;
            // pixel -> camera
            // x = (u - cx) / fx * z
            // y = (v - cy) / fy * z
            // z = depth / depth_scale
            point_cam(2, 0) = static_cast<double>(depth) / depthScale;
            point_cam(0, 0) = (u - cx) / fx * point_cam(2, 0);
            point_cam(1, 0) = (v - cy) / fy * point_cam(2, 0);
            // camera -> world
            Eigen::Vector3d point_world = T * point_cam;
            
            // 建立点云
            // x y z b g r
            PointT point;
            point.x = point_world(0, 0);
            point.y = point_world(1, 0); 
            point.z = point_world(2, 0);
            point.b = color_img.data[v * color_img.step + u * color_img.channels()];
            point.g = color_img.data[v * color_img.step + u * color_img.channels() + 1];
            point.r = color_img.data[v * color_img.step + u * color_img.channels() + 2];
            // pixel点云 -> image点云
            PointCloud_curr->points.push_back(point);
        }

        // 深度滤波 和 离群点剔除
        PointCloud::Ptr tmp(new PointCloud);
        pcl::StatisticalOutlierRemoval<PointT> statistical_filter;
        statistical_filter.setMeanK(50);
        statistical_filter.setStddevMulThresh(1.0);
        statistical_filter.setInputCloud(PointCloud_curr);
        statistical_filter.filter(*tmp);
        *PointCloud_total += *tmp;
    }

    PointCloud_total->is_dense = false;
    cout << "The sum of Points are: " << PointCloud_total->size() << "points" << endl;

    // 体素滤波
    pcl::VoxelGrid<PointT> voxel_filter;
    // 分辨率
    double resolution = 0.03;
    voxel_filter.setLeafSize(resolution, resolution, resolution);
    PointCloud::Ptr tmp(new PointCloud);
    voxel_filter.setInputCloud(PointCloud_total);
    voxel_filter.filter(*tmp);
    tmp->swap(*PointCloud_total);

    cout << "After filtering the sum of Points are: " << PointCloud_total->size() << "points" << endl;
    
    // 存盘
    pcl::io::savePCDFileBinary("map.pcd", *PointCloud_total);

    // // 可视化点云
    // cout << "visualizing ..." << endl;
    // boost::shared_ptr<pcl::visualization::PCLVisualizer> viewer(new pcl::visualization::PCLVisualizer("3D Viewer"));
    // // 设置背景
    // viewer->setBackgroundColor(0, 0, 0);
    // // 添加着色器
    // pcl::visualization::PointCloudColorHandlerRGBField<PointT> rgb(PointCloud_total);
    // viewer->addPointCloud<PointT>(PointCloud_total, rgb, "sample cloud");
    // viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 1, "sample cloud");
    // // 添加坐标系
    // viewer->addCoordinateSystem(1.0);
    // // 初始化相机视角
    // viewer->initCameraParameters();
    // while (!viewer->wasStopped()) {
    //     viewer->spinOnce(100); // 刷新窗口
    // }

    return 0;
}
