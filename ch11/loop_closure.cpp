#include <iostream>
#include <string>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/features2d/features2d.hpp>

#include "DBoW3/DBoW3.h"

using namespace std;
using namespace cv;
// 使用字典 vocabulary,yml.gz 进行词袋模型回环检测

int main(int argc, char **argv) {
    // 读取 词典 和 图片
    cout << "reading database .." << endl;
    // DBoW3::Vocabulary vocab("./vocabulary.yml.gz");
    DBoW3::Vocabulary vocab("./vocab_larger.yml.gz");
    if (vocab.empty()) {
        cerr << "vocabulary does not exist .." << endl;
        return 1;
    }
    
    cout << "reading images .." << endl;
    vector<Mat> images;
    for (int i = 0; i < 10; i++) {
        string path = "./data/" + to_string(i + 1) + ".png";
        images.push_back(imread(path));
    } 
    
    // ORB 特征检测
    cout << "detecting ORB features ..." << endl;
    Ptr<Feature2D> detect = ORB::create();
    vector<Mat> descriptors;
    for (Mat image:images) {
        vector<KeyPoint> keypoints;
        Mat descriptor;
        detect->detectAndCompute(image, Mat(), keypoints, descriptor);
        descriptors.push_back(descriptor);
    }

    // 相似度计算
    // image 和 image 之间两两进行对比
    cout << "comparing images and images " << endl;
    for (int i = 0; i < images.size(); i++) {
        DBoW3::BowVector v1;
        vocab.transform(descriptors[i], v1);
        for (int j = i; j < images.size(); j++) {
            DBoW3::BowVector v2;
            vocab.transform(descriptors[j], v2);
            double score = vocab.score(v1, v2);
            cout << "image" << i << " vs image" << j <<" : " << score << endl;
        }
        cout << endl;
    }

    // image 和 database 之间进行对比
    cout << "comparing images with database " << endl;
    DBoW3::Database db(vocab, false, 0);
    for (int i = 0; i < descriptors.size(); i++) {
        db.add(descriptors[i]);
    }
    cout << "database info " << db << endl;
    for (int i = 0; i < descriptors.size(); i++) {
        DBoW3::QueryResults ret;
        db.query(descriptors[i], ret, 4);
        cout << "searching for image " << i << ret  << endl << endl;
    }
    cout << "done" << endl;
    return 0;
}