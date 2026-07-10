#include "dense.h"
#include "matrix.h"
#include "mnist.h"
#include <iostream>
#include <vector>

#define SAMPLE_NUM 2000
#define SYN_NUM 1000
#define INPUT_DIM 784
#define HIDDEN_DIM 128
#define OUTPUT_DIM 10
#define LR 0.01f
#define EPOCHS 10

using namespace std;

int predict_label(const Matrix& y_hat) {
    int predicted_label = 0;
    float max_value = y_hat(0, 0);
    for (int j = 1; j < OUTPUT_DIM; j++) {
        if (y_hat(j, 0) > max_value) {
            max_value = y_hat(j, 0);
            predicted_label = j;
        }
    }
    return predicted_label;
}

int true_label(const Matrix& label) {
    for (int j = 0; j < OUTPUT_DIM; j++) {
        if (label(j, 0) == 1) {
            return j;
        }
    }
    return 0;
}

float evaluate(Dense& d1, Relu& r1, Dense& d2, const vector<MNISTSample>& samples) {
    float correct = 0.0f;
    for (int i = 0; i < samples.size(); i++) {
        Matrix z1 = d1.forward(samples[i].x);
        Matrix a1 = r1.forward(z1);
        Matrix z2 = d2.forward(a1);
        Matrix y_hat = z2.softmax();

        if (predict_label(y_hat) == true_label(samples[i].label)) {
            correct += 1.0f;
        }
    }
    return correct / static_cast<float>(samples.size());
}

int main() {
    vector<MNISTSample> samples = load_mnist(
        "data/raw/train-images-idx3-ubyte",
        "data/raw/train-labels-idx1-ubyte",
        SAMPLE_NUM
    );
    vector<MNISTSample> synthetic_samples = load_mnist(
        "data/synthetic/synthetic-mnistlike-images-idx3-ubyte",
        "data/synthetic/synthetic-mnistlike-labels-idx1-ubyte",
        SYN_NUM
    );

    int split = static_cast<int>(samples.size() * 0.8f);
    vector<MNISTSample> train_samples(samples.begin(), samples.begin() + split);
    vector<MNISTSample> test_samples(samples.begin() + split, samples.end());

    Dense d1(INPUT_DIM, HIDDEN_DIM);
    Relu r1;
    Dense d2(HIDDEN_DIM, OUTPUT_DIM);

    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        float total_loss = 0.0f;
        for (int i = 0; i < train_samples.size(); i++) {
            Matrix z1 = d1.forward(train_samples[i].x);
            Matrix a1 = r1.forward(z1);
            Matrix z2 = d2.forward(a1);
            Matrix y_hat = z2.softmax();
            total_loss += crossentropy(train_samples[i].label, y_hat);

            Matrix dz2 = y_hat - train_samples[i].label;
            Matrix da1 = d2.backward(dz2, LR);
            Matrix dz1 = r1.backward(da1);
            d1.backward(dz1, LR);
        }

        float avg_loss = total_loss / static_cast<float>(train_samples.size());
        float test_acc = evaluate(d1, r1, d2, test_samples);
        float syn_acc = evaluate(d1, r1, d2, synthetic_samples);
        cout << "epoch " << epoch + 1
             << ": loss=" << avg_loss
             << ", test_acc=" << test_acc
             << ", syn_acc=" << syn_acc << endl;
    }

    float final_test_acc = evaluate(d1, r1, d2, test_samples);
    float final_syn_acc = evaluate(d1, r1, d2, synthetic_samples);
    cout << "FINAL_TEST_ACC=" << final_test_acc << endl;
    cout << "FINAL_SYN_ACC=" << final_syn_acc << endl;
    return 0;
}
