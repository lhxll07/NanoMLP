#include <iostream>
#include <cmath>
#include <random>
#include "matrix.h"

using namespace std;

float& Matrix::operator()(int r, int c) {
    int index = cols * r + c;
    return data[index];
}

float Matrix::operator()(int r, int c) const{
    int index = cols * r + c;
    return data[index];
} 

Matrix Matrix::operator+(const Matrix& other) const{
    if(!(this->rows == other.rows && this->cols == other.cols)){
        cout << "matrix plus error" << endl;
        exit(1);
    }

    Matrix ans(rows, cols);
    for(int i = 0; i < rows * cols; i++){
        ans.data[i] = data[i] + other.data[i];
    }

    return ans;
}

Matrix Matrix::operator-(const Matrix& other) const{
    if(!(this->rows == other.rows && this->cols == other.cols)){
        cout << "matrix minus error" << endl;
        exit(1);
    }

    Matrix ans(rows, cols);
    for(int i = 0; i < rows * cols; i++){
        ans.data[i] = data[i] - other.data[i];
    }

    return ans;
}

Matrix Matrix::operator*(const Matrix& other) const{
    if(cols != other.rows){
        cout << "matrix * error" << endl;
        exit(1);
    }

    Matrix ans(rows, other.cols);

    for(int i = 0; i < rows; i++){
        for(int j = 0; j < other.cols; j++){
            for(int m = 0; m < cols; m++){
                ans(i, j) += (*this)(i, m) * other(m, j);
            }
        }
    }
    return ans;
}

Matrix Matrix::operator*(float v) const{
    Matrix ans(rows, cols);
    for(int i = 0; i < rows * cols; i++){
        ans.data[i] = data[i] * v;
    }

    return ans;
}

Matrix Matrix::ch(const Matrix& other) const{
    if(!(rows == other.rows && cols == other.cols)){
        cout << "matrix ch error" << endl;
        exit(1);
    }

    Matrix ans(rows, cols);

    for(int i = 0; i < rows; i++){
        for(int j = 0; j < cols; j++){
            ans(i, j) = (*this)(i ,j) * other(i, j);
        }
    }

    return ans;
}

Matrix Matrix::relu() const{
    Matrix ans(rows, cols);

    for(int i = 0; i < rows; i++){
        for(int j = 0; j < cols; j++){
            ans(i, j) = (*this)(i, j) > 0 ? (*this)(i, j) : 0;
        }
    }

    return ans;
}

Matrix Matrix::drelu() const{
    Matrix ans(rows, cols);

    for(int i = 0; i < rows; i++){
        for(int j = 0; j < cols; j++){
            ans(i, j) = (*this)(i, j) > 0 ? 1 : 0;
        }
    }

    return ans;
}

Matrix Matrix::softmax() const{
    if(cols > 1){
        cout << "softmax error" << endl;
        exit(1);
    }

    Matrix ans(rows, cols);

    float max = data[0];
    float plus = 0;
    for(int i = 0; i < rows; i++){
        if(data[i] > max){
            max = data[i];
        }
    }

    for(int i = 0; i < rows; i++){
        ans.data[i] = exp(data[i] - max);
        plus += ans.data[i];
    }

    for(int i = 0; i < rows; i++){
        ans.data[i] = ans.data[i] / plus;
    }

    return ans;
}

float crossentropy(const Matrix& y, const Matrix& y_hat){
    if(!(y.getRows() == y_hat.getRows() && y.getCols() == 1 && y_hat.getCols() == 1)){
        cout << "crossentropy error" << endl;
        exit(1);
    }

    int real_label = 0;
    for(int i = 0; i < y.getRows(); i++){
        if(y(i, 0) == 1){
            real_label = i;
        }
    }

    float p = y_hat(real_label, 0);
    if(p < 1e-8f){
        p = 1e-8f;
    }

    return -log(p);
}

int Matrix::getRows() const{
    return rows;
}

int Matrix::getCols() const{
    return cols;
}

void Matrix::print() const{
    for(int i = 0; i < rows * cols; i++){
        cout << data[i] << ' ';
        if( (i+1) % cols == 0){
            cout << endl;
        }
    }
}

void Matrix::fill(float v){
    for(int i = 0; i < rows * cols; i++){
        data[i] = v;
    }
}

void Matrix::randomize(float min, float max){
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<float> dist(min, max);
    for(int i = 0; i < rows * cols; i++){
        data[i] = dist(gen);
    }
}

Matrix Matrix::transpose() const{
    Matrix ans(cols, rows);
    for(int i = 0; i < cols; i++){
        for(int j = 0; j < rows; j++){
            ans(i, j) = (*this)(j, i);
        }
    }

    return ans;
}
