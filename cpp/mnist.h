#include <vector>
#include <string>
#include <fstream>
#include <cstdint>
#include <iostream>
#include "matrix.h"

#define INPUT_DIM 784
#define OUTPUT_DIM 10

using namespace std;

struct MNISTSample{
    Matrix x;
    Matrix label;
    MNISTSample() : x(INPUT_DIM, 1), label(OUTPUT_DIM, 1) {}
    MNISTSample(const Matrix& x_, const Matrix& label_) : x(x_), label(label_) {}
};

uint32_t read_be_u32(ifstream& f){
    unsigned char bytes[4];
    f.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
    uint32_t result = (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
    return result;
}

vector<MNISTSample> load_mnist(const string& image_path, const string& label_path, int limit = -1){
    ifstream imgf(image_path, ios::binary);
    ifstream lblf(label_path, ios::binary);

    if(!imgf.is_open() || !lblf.is_open()){
        cout << "Failed to open MNIST files." << endl;
        exit(1);
    }

    uint32_t magic_number_images = read_be_u32(imgf);
    uint32_t num_images = read_be_u32(imgf);
    uint32_t num_rows = read_be_u32(imgf);
    uint32_t num_cols = read_be_u32(imgf);

    uint32_t magic_number_labels = read_be_u32(lblf);
    uint32_t num_labels = read_be_u32(lblf);

    int count = num_images;
    if(limit > 0 && limit < num_images){
        count = limit;
    }

    vector<MNISTSample> samples;
    samples.reserve(count);
    for(int i = 0; i < count; i++){
        Matrix x(INPUT_DIM, 1);
        Matrix label(OUTPUT_DIM, 1);
        label.fill(0);
        for(int i = 0; i < INPUT_DIM; i++){
            unsigned char pixel;
            imgf.read(reinterpret_cast<char*>(&pixel), sizeof(pixel));
            x(i, 0) = static_cast<float>(pixel) / 255.0;
        }
        unsigned char lbl;
        lblf.read(reinterpret_cast<char*>(&lbl), sizeof(lbl));
        label(lbl, 0) = 1.0;
        samples.emplace_back(x, label);
    }
    return samples;
}