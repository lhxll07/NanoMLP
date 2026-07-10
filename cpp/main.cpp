#include "dense.h"
#include "matrix.h"
#include "mnist.h"
#include <iostream>
#include <vector>
#include <fstream>

#define SAMPLE_NUM 10000
#define INPUT_DIM 784
#define HIDDEN_DIM1 1024
#define HIDDEN_DIM2 128
#define OUTPUT_DIM 10
#define lr 0.001
#define EPOCHES 15

using namespace std;

int main(){
    vector<MNISTSample> samples = load_mnist(
        "data/raw/train-images-idx3-ubyte",
        "data/raw/train-labels-idx1-ubyte",
        SAMPLE_NUM
    );
    vector<MNISTSample> test_samples = load_mnist(
        "data/synthetic/synthetic-mnistlike-images-idx3-ubyte",
        "data/synthetic/synthetic-mnistlike-labels-idx1-ubyte",
        100
    );
    int split = samples.size() * 1;
    vector<MNISTSample> train_samples(samples.begin(), samples.begin() + split);
    // vector<MNISTSample> test_samples(samples.begin() + split, samples.end());
    Dense d1(INPUT_DIM, HIDDEN_DIM1);
    Relu r1;
    Dense d2(HIDDEN_DIM1, HIDDEN_DIM2);
    Relu r2;
    Dense d3(HIDDEN_DIM2, OUTPUT_DIM);
    // Training
    for(int epoches = 0; epoches < EPOCHES; epoches++){
        for(int i = 0; i < train_samples.size(); i++){
            Matrix z1 = d1.forward(train_samples[i].x);
            Matrix a1 = r1.forward(z1);
            Matrix z2 = d2.forward(a1);
            Matrix a2 = r2.forward(z2);
            Matrix z3 = d3.forward(a2);
            Matrix y_hat = z3.softmax();
            
            float loss = crossentropy(train_samples[i].label, y_hat);

            Matrix dz3 = y_hat - train_samples[i].label;
            Matrix da2 = d3.backward(dz3, lr);
            Matrix dz2 = r2.backward(da2);
            Matrix da1 = d2.backward(dz2, lr);
            Matrix dz1 = r1.backward(da1);
            d1.backward(dz1, lr);

            if(i % 100 == 0){
                cout << "Epoch: " << epoches << ", Sample: " << i << ", Loss: " << loss << endl;
            }
        }
    }

    // Testing
    float acc_num = 0;
    for(int i = 0; i < test_samples.size(); i++){
        Matrix z1 = d1.forward(test_samples[i].x);
        Matrix a1 = r1.forward(z1);
        Matrix z2 = d2.forward(a1);
        Matrix a2 = r2.forward(z2);
        Matrix z3 = d3.forward(a2);

        Matrix y_hat = z3.softmax();
        
        int predicted_label = 0;
        float max = y_hat(0, 0);
        for(int j = 1; j < OUTPUT_DIM; j++){
            if(y_hat(j, 0) > max){
                max = y_hat(j, 0);
                predicted_label = j;
            }
        }
        int true_label = 0;
        for(int j = 0; j < OUTPUT_DIM; j++){
            if(test_samples[i].label(j, 0) == 1){
                true_label = j;
                break;
            }
        }
        if(true_label == predicted_label){
            acc_num += 1;
        }
        cout << "Sample: " << i << ", True: " << true_label << ", Predicted: " << predicted_label << endl;
    }
    float acc_rate = acc_num / test_samples.size();
    cout << "Accuracy: " << acc_rate << endl;

    return 0;
}
