#pragma once
#include <iostream>
#include <random>
#include <vector>
#include <Eigen/Dense>
#include <memory>
#include <highfive/H5Easy.hpp>
/*
Implement ANN as doubly linked list. Where each Node represent a layer in NN.
*/

class Node
{
public:
    Eigen::VectorXd data;
    Eigen::MatrixXd weight;
    Eigen::VectorXd bias;
    Eigen::VectorXd z_value;
    Eigen::VectorXd delta;
    std::string activation_function;   // No of hidden layer
    Eigen::MatrixXd Grad_W;
    Eigen::VectorXd Grad_B;

    std::shared_ptr<Node> next_node;
    std::weak_ptr<Node> prev_node;
    Node() = default;
    ~Node() = default;

};

class ANN
{
private:
                //data
   std::shared_ptr<Node> head;
   std::shared_ptr<Node> tail;   
   double eta;
   double lambda_1;
   double lambda_2;
   Eigen::VectorXd target;
   std::vector<std::vector<double>> training_dataset;
   std::vector<std::vector<double>> testing_dataset;
   int train_batch_size;
   std::mt19937 seed_random;
   std::vector<std::vector<double>> batch_train_data;
   std::vector<std::vector<double>> batch_target_data;
   std::string cost_func;
  
   H5Easy::File file;
   int epoch_size;

public:
    ANN(int no_features, const std::string & path_to_save);
    void add_layer(int no_neurons,std::string act_func);
    void forward_propagation();  // Implement forward propagation and store data in NN
    void backward_propagation(); // Implement forward propagation and store data in NN
    void update_weights(const int & current_batch_size);  // Update Weights and Biases after stochastic gradient descent.
    void initialize_gradient();
    void prepare_neural_netowrk(const std::vector<std::vector<double>> & train_data,
        const std::vector<std::vector<double>> & test_data, 
        const int & batch_size,const double & eta_,const double & lamb1,const double& lamb2,const int & epoch, const std::string & cost_function, std::mt19937 & seed);
    

    double cost_function();
    Eigen::VectorXd cost_derivative();
    void suffle_data(const std::vector<std::vector<double>> & all_data, const int & data_size);

    double predict(std::vector<double> features); 
    void train();
    void store_nn();
    double regularization_cost();
    Eigen::MatrixXd regularization_gradient(const Eigen::MatrixXd & Weight);


    ~ANN()=default;
};

void GetUserParam( int argc, char *argv[], double & learning_rate, int & batch_size, int & epoch);
std::vector<double> line_to_vector(const std::string& line); // Helping function to extract CSV Table.
std::vector<std::vector<double>> read_csv(const std::string & path_to_file);

Eigen::VectorXd sigmoid(const Eigen::VectorXd & Z_L);
Eigen::VectorXd sigmoid_derivative(const Eigen::VectorXd & Z_L);
Eigen::VectorXd relu(const Eigen::VectorXd & Z_L);

Eigen::VectorXd relu_derivative(const Eigen::VectorXd & Z_L);

Eigen::VectorXd sigma_function(const Eigen::VectorXd & z_l,const std::string& activ_func);
Eigen::VectorXd sigma_derivative(const Eigen::VectorXd & z_l,const std::string& activ_func);


double mean(const std::vector<double> & data_vec);
double standard_deviation(const std::vector<double> & data_vec);

std::vector<double> norm(const std::vector<double> & data);

void normalise_data(std::vector<std::vector<double>> & data);
Eigen::MatrixXd sign_matrix(const Eigen::MatrixXd& mat);
