#include <iostream>
#include <opencv2/core/core.hpp>
#include <opencv2/features2d/features2d.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/imgproc.hpp>

using namespace std;
using namespace cv;

Mat K = (Mat_<double>(3, 3) << 520.9, 0, 325.1, 0, 521.0, 249.7, 0, 0, 1);

void find_feature_matches(const Mat &img_1, const Mat &img_2, 
                          vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                          vector<DMatch> &matches);
void pose_estimate_2d2d(vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                        vector<DMatch> &matches, Mat &R, Mat &t);

void triangulation(vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                   vector<DMatch> &matches,
                   const Mat &R, const Mat &t,
                   vector<Point3d> &points);

inline Scalar get_color(float depth) {
    float up_depth = 50, low_depth = 10, dep_range = up_depth - low_depth;
    if(depth > up_depth) depth = up_depth;
    if(depth < low_depth) depth = low_depth;
    return Scalar(255 * depth / dep_range, 0, 255 * (1 - depth / dep_range));
}

Point2d pixel2camera(const Point2d &p, const Mat K); 

int main(int argc, char **argv) {
    if (argc != 3) {
        cerr << "usage : pose_estimate_2d2d image1 image2" << endl;
        return 1;
    }
    
    Mat img1 = imread(argv[1], IMREAD_COLOR);
    Mat img2 = imread(argv[2], IMREAD_COLOR);
    assert(img1.data && img2.data && "Can not load images!");

    // 特征提取与匹配部分
    vector<KeyPoint> keypoints_1, keypoints_2;
    vector<DMatch> matches;
    find_feature_matches(img1, img2, keypoints_1, keypoints_2, matches);
    cout << "共找到：" << matches.size() << "组匹配点" << endl;

    // 相机运动估计
    Mat R, t;
    pose_estimate_2d2d(keypoints_1, keypoints_2, matches, R, t);

    // 三角化
    vector<Point3d> points;
    triangulation(keypoints_1, keypoints_2, matches, R, t, points);

    // 验证三角化点与特征点的重投影关系
    Mat img1_plot = img1.clone();
    Mat img2_plot = img2.clone();
    for(int i = 0; i < matches.size(); i++) {
        
        float depth1 = points[i].z;
        cout << "depth : " << depth1 << endl;
        circle(img1_plot, keypoints_1[matches[i].queryIdx].pt, 2, get_color(depth1), 2);

        Mat pt2_trans = R * (Mat_<double>(3, 1) << points[i].x, points[i].y, points[i].z) + t;
        float depth2 = pt2_trans.at<double>(2, 0);
        circle(img2_plot, keypoints_2[matches[i].trainIdx].pt, 2, get_color(depth2), 2);
    }
    imshow("img_1", img1_plot);
    imshow("img_2", img2_plot);
    waitKey();
    return 0;
}

Point2d pixel2camera(const Point2d &p, const Mat K) {
    return Point2d((p.x - K.at<double>(0, 2)) / K.at<double>(0, 0),
                   (p.y - K.at<double>(1, 2)) / K.at<double>(1, 1));
}

void find_feature_matches(const Mat &img_1, const Mat &img_2, 
                          vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                          vector<DMatch> &matches) {
    // 初始化
    Mat descriptors_1, descriptors_2;
    vector<DMatch> match;  // 预存匹配特征点
    Ptr<FeatureDetector> detector = ORB::create();
    Ptr<DescriptorExtractor> descriptor = ORB::create();
    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create("BruteForce-Hamming");

    // Oriented Fast特征检测
    detector->detect(img_1, keypoints_1);
    detector->detect(img_2, keypoints_2);

    // 生成BRIEF描述子
    descriptor->compute(img_1, keypoints_1, descriptors_1);
    descriptor->compute(img_2, keypoints_2, descriptors_2);

    // 特征匹配
    matcher->match(descriptors_1, descriptors_2, match);
    // 根据Hamming距离筛选匹配点
    double min_dist = 10000, max_dist = 0;
    for (int i = 0; i < descriptors_1.rows; i++) {
        double dist = match[i].distance;
        if(dist < min_dist) min_dist = dist;
        if(dist > max_dist) max_dist = dist;
    }
    printf("-- Max dist : %f \n", max_dist);
    printf("-- Min dist : %f \n", min_dist);

    for (int i = 0; i < descriptors_1.rows; i++) {
        if(match[i].distance < max(2 * min_dist, 30.0)) matches.push_back(match[i]);
    }
}

void pose_estimate_2d2d(vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                        vector<DMatch> &matches, Mat &R, Mat &t) {
    Mat K = (Mat_<double>(3, 3) << 520.9, 0, 325.1, 0, 521.0, 249.7, 0, 0, 1);
    
    vector<Point2f> points_1, points_2;
    for(int i = 0; i < (int) matches.size(); i++) {
        points_1.push_back(keypoints_1[matches[i].queryIdx].pt);
        points_2.push_back(keypoints_2[matches[i].trainIdx].pt);
    }
    // 计算基础矩阵
    Mat fundmental_matrix;
    fundmental_matrix = findFundamentalMat(points_1, points_2, FM_8POINT);
    cout << "fundamental matrix is:" << endl << fundmental_matrix << endl;

    // 计算本质矩阵
    // 下面是opencv2的老接口
    // Point2f principal_point(325.1, 249.7);
    // double focal_length = 521;
    Mat essential_matrix;
    essential_matrix = findEssentialMat(points_1, points_2, K);
    cout << "essential matrix is:" << endl << essential_matrix <<endl;

    // 计算单应矩阵
    Mat homography_matrix;
    homography_matrix = findHomography(points_1, points_2, RANSAC, 3);
    cout << "homography matrix is:" << endl << homography_matrix <<endl;

    // 计算相机外参数（旋转和平移矩阵）
    recoverPose(essential_matrix, points_1, points_2, K, R, t);
    cout << "R is " << endl << R << endl;
    cout << "t is" << endl << t << endl;
}

void triangulation(vector<KeyPoint> &keypoints_1, vector<KeyPoint> &keypoints_2,
                   vector<DMatch> &matches,
                   const Mat &R, const Mat &t,
                   vector<Point3d> &points) {
    Mat T1 = (Mat_<float>(3, 4) << 
              1, 0, 0, 0,
              0, 1, 0, 0,
              0, 0, 1, 0);
    Mat T2 = (Mat_<float>(3, 4) << 
              R.at<double>(0, 0), R.at<double>(0, 1), R.at<double>(0, 2), t.at<double>(0, 0),
              R.at<double>(1, 0), R.at<double>(1, 1), R.at<double>(1, 2), t.at<double>(1, 0),
              R.at<double>(2, 0), R.at<double>(2, 1), R.at<double>(2, 2), t.at<double>(2, 0));
    
    
    vector<Point2f> pts_1, pts_2;
    
    //像素坐标系转化为相机坐标系
    for (DMatch m : matches) {
        pts_1.push_back(pixel2camera(keypoints_1[m.queryIdx].pt, K));
        pts_2.push_back(pixel2camera(keypoints_2[m.trainIdx].pt, K));
    }
    
    Mat pts_4d;
    triangulatePoints(T1, T2, pts_1, pts_2, pts_4d);

    // 齐次坐标转化
    for (int i = 0; i < pts_4d.cols; i++) {
        Mat x = pts_4d.col(i);
        x /= x.at<float>(3, 0);
        Point3d p(
            x.at<float>(0, 0),
            x.at<float>(1, 0),
            x.at<float>(2, 0));
        points.push_back(p);
    }
}
