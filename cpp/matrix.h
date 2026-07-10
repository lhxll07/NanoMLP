#ifndef MATRIX_H
#define MATRIX_H
#include <vector>

class Matrix{
    private:
    int rows;
    int cols;
    std::vector<float> data;
    public:
    Matrix(int r, int c) : rows(r), cols(c), data(rows * cols) {}
    Matrix(const Matrix& other) : rows(other.rows), cols(other.cols), data(other.data) {}
    float& operator()(int r, int c);
    float operator()(int r, int c) const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(float v) const;
    Matrix ch(const Matrix& other) const;
    Matrix relu() const;
    Matrix drelu() const;
    Matrix softmax() const;
    friend float crossentropy(const Matrix& hat, const Matrix& a);
    int getRows() const;
    int getCols() const;
    void print() const;
    void fill(float v);
    void randomize(float min, float max);
    Matrix transpose() const;
};

float crossentropy(const Matrix& y, const Matrix& y_hat);

#endif
