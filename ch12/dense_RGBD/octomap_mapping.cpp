#include <iostream>
#include <fstream>

#include <boost/format.hpp>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>

#include <Eigen/Geometry>
#include <octomap/octomap.h>

using namespace std;

int main(int argc, char **argv) {
    vector<cv::Mat> color_imgs, depth_imgs;
    vector<Eigen::Isometry3d> poses;

    ifstream fin("./data/pose.txt");
    if (!fin) {
        cerr << "cannot find pose file ..." << endl;
        return 1; 
    }

    for (int i = 0; i < 5; i++) {
        boost::format name("./data/%s/%d.%s");
        cv::Mat color_img = cv::imread((name % "color" % (i + 1) % "png").str());
        cv::Mat depth_img = cv::imread((name % "depth" % (i + 1) % "png").str(), -1);
        color_imgs.push_back(color_img);
        depth_imgs.push_back(depth_img);
        double pose[7];
        // x, y, z, q_x, q_y, q_z, q_w
        for (int j = 0; j < 7; j++) fin >> pose[j];
        Eigen::Quaterniond q(pose[6], pose[3], pose[4], pose[5]);
        Eigen::Isometry3d T(q);
        T.pretranslate(Eigen::Vector3d(pose[0], pose[1], pose[2]));
        poses.push_back(T);
    }

    // 相机内参 
    double cx = 319.5;
    double cy = 239.5;
    double fx = 481.2;
    double fy = -480.0;
    double depthScale = 5000.0;

    cout << "converting into octomap ..." << endl;
    // 构建八叉树
    octomap::OcTree tree(0.01);

    for (int i = 0; i < 5; i++) {
        cout << "loading image:" << i+1 << endl;
        cv::Mat color = color_imgs[i];
        cv::Mat depth = depth_imgs[i];
        Eigen::Isometry3d T_W_C = poses[i];

        octomap::Pointcloud cloud;
        for (int v = 0; v < color.rows; v++)
        for (int u = 0; u < color.cols; u++) {
            unsigned int d = depth.ptr<unsigned short>(v)[u];
            if (d == 0) continue;
            Eigen::Vector3d point;
            point[2] = static_cast<double>(d) / depthScale;
            point[0] = (u - cx) * point[2] / fx;
            point[1] = (v - cy) * point[2] / fy;

            Eigen::Vector3d point_W = T_W_C * point;
            cloud.push_back(point_W[0], point_W[1], point_W[2]);
        }
        Eigen::Vector3d trans = T_W_C.translation();
        octomap::point3d sensorOrigin(trans.x(), trans.y(), trans.z());
        tree.insertPointCloud(cloud, sensorOrigin);
    }

    tree.updateInnerOccupancy();
    cout << "saving octomap ..." << endl;
    tree.writeBinary("octomap.bt");
}