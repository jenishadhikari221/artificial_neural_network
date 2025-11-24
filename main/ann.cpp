# include <ann.hpp>
#include <iostream>
#include <fstream>
#include <Eigen/Dense>
#include<random>
#include <highfive/H5Easy.hpp>

int main(int argc, char *argv[]){


    int batch_size = 10000;
    double learning_rate = 0.1;
    double l1_regul = 0.001;
    double l2_regul = 0.001;
    int epoch = 10;

    GetUserParam(argc,argv,learning_rate,batch_size,epoch);
    
    std::string path = "../data/train.csv";
    std::string path_to_sotre = "../data/ann_with_over"+std::to_string(batch_size)+"_eta_"+std::to_string(learning_rate)+"_epoch_"+std::to_string(epoch)+".h5";
    std::string path_test = "../data/test.csv";

   

    std::random_device device;
    //size_t seed{12345678910};
    //std::mt19937 engine(seed);
    std::mt19937 engine(device());

    std::vector<std::vector<double>> train_data = read_csv(path);
    normalise_data(train_data);

     std::vector<std::vector<double>> test_data = read_csv(path_test);
    normalise_data(test_data);

    
    int no_feature = train_data[0].size() - 2;

    ANN My_Neural_Network(no_feature,path_to_sotre);
    My_Neural_Network.add_layer(10,"relu");
    My_Neural_Network.add_layer(2,"relu");
    My_Neural_Network.add_layer(1,"sigmoid");
    My_Neural_Network.prepare_neural_netowrk(train_data,test_data,batch_size,learning_rate,l1_regul,l2_regul,epoch,"cross_entropy",engine);
    My_Neural_Network.train();


    My_Neural_Network.store_nn();

    std::vector<double> temp_train_data;
    std::cout<<"Entering Perdict mode!\n";
    for( int i = 0; i<20; i++){
        temp_train_data = test_data[i];
        temp_train_data.erase(temp_train_data.begin()); // remove class
        temp_train_data.pop_back();                     // remove id
        
        std::cout<<" From NN: "<<My_Neural_Network.predict(temp_train_data) <<" Expected result: " <<test_data[i][0] <<std::endl;
    }
    return 0;
}


