#include<ann.hpp>
#include <Eigen/Dense>
#include <memory>
#include<math.h>
#include<fstream>
#include<string>
#include<typeinfo>
#include <highfive/H5Easy.hpp>
#include <limits>


// Initilize NN
ANN::ANN(int no_features,const std::string & path_to_save)
    : file(path_to_save, HighFive::File::Overwrite)
{
    std::shared_ptr<Node> node = std::make_shared<Node>();
    node->data = Eigen::VectorXd::Zero(no_features);
    node->prev_node.lock() = nullptr;
    node->next_node = nullptr;
    head = node;
    tail = node;
}

// Add new layer

void ANN::add_layer(int no_neurons,std::string act_func){
    std::shared_ptr<Node> node = std::make_shared<Node>();

    int prev_layer_neurons = tail->data.size();

    node->weight = Eigen::MatrixXd::Random(no_neurons,prev_layer_neurons);
    node->bias = Eigen::VectorXd::Zero(no_neurons);
    node->Grad_W = Eigen::MatrixXd::Zero(no_neurons,prev_layer_neurons);
    node->Grad_B = Eigen::VectorXd::Zero(no_neurons);
    node->data   = Eigen::VectorXd::Zero(no_neurons);
    node->activation_function = act_func;
    node->prev_node = tail;
    tail->next_node = node;
    tail = node;
    node->next_node = nullptr;
        
}

void ANN::forward_propagation(){
    // implement training
    std::shared_ptr<Node> current_layer = head;
    int layer = 0;  // layer 
    Eigen::VectorXd prev_layer_data;
    Eigen::VectorXd z_l;
    Eigen::VectorXd activation       ;

    // forward propogation
    while(current_layer != nullptr){
        if(layer == 0){
            // input layer
            prev_layer_data = current_layer->data;
            current_layer = current_layer->next_node; // next layer
            layer++;
            continue;
        }

        z_l = current_layer->weight * prev_layer_data + current_layer->bias;

        current_layer->z_value = z_l;

        activation = sigma_function(z_l,current_layer->activation_function); // Activation
        current_layer->data = activation;             // update current layer
        prev_layer_data = activation;        // Previous data for next layer
        current_layer = current_layer->next_node;     // next layer
        layer++;
    }

}

void ANN::backward_propagation(){
    std::shared_ptr<Node> output_node;
    std::shared_ptr<Node> current_node;
    std::shared_ptr<Node> Prev_Node;
    std::shared_ptr<Node> Next_Node;
    Eigen::VectorXd next_weight_T_delta ;
    Eigen::VectorXd layer_error ;
    Eigen::MatrixXd temp_weight;
    Eigen::VectorXd Z_L;

    output_node = tail;     // Last layer
    Prev_Node = output_node->prev_node.lock();

    Z_L = output_node->z_value;

    Eigen::VectorXd error = cost_derivative();

    Eigen::VectorXd sig_derivative = sigma_derivative(Z_L,output_node->activation_function);

    // Calculate delta for output layer
    output_node->delta = error.array() * sig_derivative.array();

    Eigen::VectorXd prev_activation = Prev_Node->data;

    Eigen::MatrixXd a  = output_node->delta * prev_activation.transpose();
    
    output_node->Grad_W = output_node->Grad_W + a;
    output_node->Grad_B = output_node->Grad_B+output_node->delta;

    // Backpropagate through hidden layers

    current_node = Prev_Node;
    while (current_node->prev_node.lock() != nullptr)
    {
        Next_Node = current_node->next_node;
        Prev_Node = current_node->prev_node.lock();

        // Calculate delta for current layer
        
        next_weight_T_delta = Next_Node->weight.transpose() * Next_Node->delta;
        Z_L = current_node->z_value;
        sig_derivative = sigma_derivative(Z_L,current_node->activation_function);
        layer_error = next_weight_T_delta.array() * sig_derivative.array();
        current_node->delta = layer_error;
        prev_activation = Prev_Node->data;
        
        temp_weight = current_node->weight;
        temp_weight = regularization_gradient(temp_weight);
        a  = layer_error * prev_activation.transpose() + temp_weight;

        // Add Gradient of current layer
        current_node->Grad_W = current_node->Grad_W + a;

        current_node->Grad_B = current_node->Grad_B + layer_error;
        current_node = Prev_Node;
        

    }
    
}

void ANN::train(){
    std::vector<double> temp_vector;
    std::vector<double> train_cost_vector;
    std::vector<double> test_cost_vector;
    Eigen::VectorXd Input_data;
    Eigen::VectorXd Target_data;
    double training_cost,test_cost,average_cost,error;
    int cost_size;

    

    for(int e = 0; e < epoch_size;e++){
        int train_data_size = training_dataset.size();

        suffle_data(training_dataset,train_data_size);  // Suffle data
        
        average_cost = 0.0;
        cost_size = 0;
        for(int batch = 0; batch < (train_data_size/train_batch_size); batch++){
            initialize_gradient();                      // Set gradient for each layer to zero.

            // Start mini batch
            for(int mini_batch = 0; mini_batch < train_batch_size; mini_batch++){

                temp_vector = batch_train_data[batch+mini_batch];
                Input_data  = Eigen::Map<Eigen::VectorXd,Eigen::Aligned>(temp_vector.data(),temp_vector.size());
                temp_vector = batch_target_data[batch+mini_batch];
                Target_data  = Eigen::Map<Eigen::VectorXd,Eigen::Aligned>(temp_vector.data(),temp_vector.size());


                head->data = Input_data;
                target = Target_data;


                forward_propagation();

                backward_propagation();

                error = cost_function();
                average_cost += error;
                cost_size++;
            }        

            update_weights(train_batch_size); // After each mini batch update weigths and biases
        }
        
        
        training_cost = average_cost / (double) cost_size;
        train_cost_vector.push_back(training_cost);       
        

        // Testing start
        

        int test_dataSize = testing_dataset.size();
        suffle_data(testing_dataset,test_dataSize);
        average_cost = 0.0;
        cost_size = 0;
        for(int batch = 0; batch < test_dataSize; batch++){

            temp_vector = batch_train_data[batch];
            Input_data  = Eigen::Map<Eigen::VectorXd,Eigen::Aligned>(temp_vector.data(),temp_vector.size());
            temp_vector = batch_target_data[batch];
            Target_data  = Eigen::Map<Eigen::VectorXd,Eigen::Aligned>(temp_vector.data(),temp_vector.size());


            head->data = Input_data;
            target = Target_data;
            
            forward_propagation();
            
            error = cost_function();
            average_cost += error;
            cost_size++;
        } 
        test_cost = average_cost / (double) cost_size;
        test_cost_vector.push_back(test_cost);      
        
        std::cout<<"Epoch completed: "<<e <<" Training Cost: "<<training_cost <<"\n";

        
    }
    // Store training and test cost.
    H5Easy::dump(file,"/cost/training",train_cost_vector);
    H5Easy::dump(file,"/cost/testing",test_cost_vector);


    
}

void ANN::initialize_gradient(){
    std::shared_ptr<Node> node = tail; 
    while(node->prev_node.lock() != nullptr){
        int B_size = node->Grad_B.size();
        int row = node->Grad_W.rows();
        int col = node->Grad_W.cols();
        node->Grad_W = Eigen::MatrixXd::Zero(row,col);
        node->Grad_B = Eigen::VectorXd::Zero(B_size);
        node = node->prev_node.lock();
       // std::cout<<"In layer: "<<layer<<" row: "<<row<<" col: "<<col<<" b size: "<<B_size<<"\n";
    }


}

void ANN::update_weights(const int & current_batch_size){
    std::shared_ptr<Node> node = tail; 
    Eigen::MatrixXd Weight;
    Eigen::VectorXd Bias;
    while(node->prev_node.lock() != nullptr){
        Weight = (eta/(double) current_batch_size)*node->Grad_W;
        Bias = (eta/(double) current_batch_size)*node->Grad_B;
        node->weight = node->weight - Weight;
        node->bias   = node->bias  - Bias;
        node = node->prev_node.lock();
    }

}

Eigen::VectorXd sigmoid(const Eigen::VectorXd & Z_L){
    // implement sigmoid function

    int N = Z_L.size();
    Eigen::VectorXd sigmoid_output(N);
    for(int i=0;i<N;i++){
        sigmoid_output(i) = 1.0/(1.0+std::exp(-1.0*Z_L(i)));
        }
    return sigmoid_output;
}

Eigen::VectorXd sigmoid_derivative(const Eigen::VectorXd & Z_L){
    // implement sigmoid function
    Eigen::VectorXd a = sigmoid(Z_L);
    Eigen::VectorXd sigmoid_deriv = a.array() * (1.0 - a.array());
    return sigmoid_deriv;
}

Eigen::VectorXd relu(const Eigen::VectorXd & Z_L){
    // implement sigmoid function

    int N = Z_L.size();
    Eigen::VectorXd relu_output(N);
    for(int i=0;i<N;i++){
        if (Z_L(i) > 0.0){
            relu_output(i) = Z_L(i);
        }
        else{
            relu_output(i) = 0.0;
        }
    
    }
    return relu_output;
}

Eigen::VectorXd relu_derivative(const Eigen::VectorXd & Z_L){
    int N = Z_L.size();
    Eigen::VectorXd relu_deriv_output(N);
    for(int i=0;i<N;i++){
        if (Z_L(i) > 0.0){
            relu_deriv_output(i) = 1.0;
        }
        else{
            relu_deriv_output(i) = 0.0;
        }
    
    }
    return relu_deriv_output;
}

Eigen::VectorXd sigma_function(const Eigen::VectorXd & z_l,const std::string& activ_func){
    if (activ_func == "sigmoid"){
        return sigmoid(z_l);
    }
    else if (activ_func == "relu"){
        return relu(z_l);
        }
    else{
        std::cerr << "Error: Activation function not recognized." << std::endl; 
        exit(1);
        }

}

Eigen::VectorXd sigma_derivative(const Eigen::VectorXd & z_l,const std::string& activ_func){
    if (activ_func == "sigmoid"){
        return sigmoid_derivative(z_l);
    }
    else if (activ_func == "relu"){
        return relu_derivative(z_l);
        }
    else{
        std::cerr << "Error: Activation function not recognized." << std::endl; 
        exit(1);
        }

}
    





std::vector<double> line_to_vector(const std::string& line){

    int location = 0;

    std::vector<double> element;
    std::string new_line = line;
    std::string number;
    while(location >=0){
        location = new_line.find(",");
        number  = new_line.substr(0,location);
        try{
            element.push_back(std::stod(number));
        }
        catch (const std::invalid_argument& ia){
            std::cerr << "Not a number." << std::endl;
            element.clear();
            return element;
        }
        new_line = new_line.substr(location+1,new_line.length());
    }

    return element;
}

std::vector<std::vector<double>> read_csv(const std::string & path_to_file){

    
    std::ifstream file;
    file.open(path_to_file);
    if(!file.is_open()){
        std::cerr <<"Error opening file";
        std::exit(-1);
    }
    std::string line;
    std::vector<double> first_line;
    std::vector<std::vector<double>> data;
    int first_i = 0;
    while (std::getline(file,line))
    {
        if(first_i == 0){
            first_i++;
            continue;
        }
        first_i++;
        first_line = line_to_vector(line);
        if(!(first_line.size()==0)){
            data.push_back(first_line);
        }

    }   
    return data;
}
Eigen::MatrixXd sign_matrix(const Eigen::MatrixXd& mat) {
    return mat.unaryExpr([](double val) {
        return (val > 0) ? 1.0 : (val < 0) ? -1.0 : 0.0;
    });
}

Eigen::MatrixXd ANN::regularization_gradient(const Eigen::MatrixXd & Weight){
    Eigen::MatrixXd regularization;

    regularization = lambda_1 * sign_matrix(Weight) + 2.0*lambda_2*Weight;
    return regularization;
}

void ANN::prepare_neural_netowrk(const std::vector<std::vector<double>> & train_data,
        const std::vector<std::vector<double>> & test_data, 
        const int & batch_size,const double & eta_,const double & lamb1,const double& lamb2,const int & epoch, const std::string & cost_function, std::mt19937 & seed){

    training_dataset = train_data;
    testing_dataset = test_data;
    seed_random = seed;
    train_batch_size = batch_size;
    eta = eta_;
    cost_func = cost_function;
    epoch_size = epoch;
    lambda_1 = lamb1;
    lambda_2 = lamb2;
    }



void ANN::suffle_data(const std::vector<std::vector<double>> & all_data, const int & data_size){
    
    std::vector<std::vector<double>> shuffled = all_data;

    // Shuffle in-place
    std::shuffle(shuffled.begin(), shuffled.end(), seed_random);

    // Clear containers
    batch_train_data.clear();
    batch_target_data.clear();
    std::vector<double> temp ;
    std::vector<double> target;

    for (int i = 0; i  < data_size; ++i) {
        temp = shuffled[i];
        target = { temp[0] }; // First element is label
        temp.erase(temp.begin());                // Remove label
        temp.pop_back();                         // Remove ID

        batch_train_data.push_back(temp);
        batch_target_data.push_back(target);
    }

}

double ANN::cost_function(){
    std::unordered_map<std::string,int> cost_func_list;
    cost_func_list["mse"] = 0;
    cost_func_list["cross_entropy"] = 1;
    int cost_id = cost_func_list[cost_func];
    double cost,temp_cost ;
    int N = target.size();
    std::shared_ptr<Node> output_layer;
    Eigen::VectorXd output_activation;
    double epsion = 1e-18;
    double regularization;
    switch(cost_id){
        case 0:  
        /*  
            std::shared_ptr<Node> output_layer = tail;
            Eigen::VectorXd output_activation = output_layer->data;
            Eigen::VectorXd error = output_activation - target;
            cost = (error*error).sum();
            return 0.5*cost;
            break; */
            std::cout<<"Have to implement later!!!! #\n";
            exit(1);
            break;
        case 1:
            output_layer = tail;
            output_activation = output_layer->data;
            temp_cost = 0.0;
            for(int i{0};i<N;i++){

                if(output_activation(i) == 0){
                    temp_cost += target(i)*std::log(epsion)+ (1.0-target(i)*std::log(1.0-epsion));

                }
                else if(output_activation(i)== 1) {
                    temp_cost += (1.0-target(i))*(std::log(epsion));
                }
                else{
                    temp_cost += target(i)*std::log(output_activation(i)) + (1.0-target(i))*std::log(1.0-output_activation(i));
                }
               

            }

            cost = -1.0*temp_cost;
            regularization = regularization_cost();
            
            return cost+regularization;
            break;
        default:
            std::cout<<"No such cost function! \n";
                exit(0);
            return -1;

    }
}

Eigen::VectorXd ANN::cost_derivative(){
    std::unordered_map<std::string,int> cost_func_list;
    cost_func_list["mse"] = 0;
    cost_func_list["cross_entropy"] = 1;
    int cost_id = cost_func_list[cost_func];
    double temp_cost;
    int N = target.size();
    std::shared_ptr<Node> output_layer;
    Eigen::VectorXd output_activation;
    Eigen::VectorXd error(N);
    double epsilon = 1e-18;

    switch(cost_id){
        case 0:   
        /* 
            std::shared_ptr<Node> output_layer = tail;
            Eigen::VectorXd output_activation = output_layer->data;
            Eigen::VectorXd error = output_activation - target;
            return error;
            break;
            */
           std::cout<<"Have to implement later!!!! #\n";
           exit(1);
           break;
        case 1:
            output_layer = tail;
            output_activation = output_layer->data;
            for(int i{0};i<N;i++){
                if(output_activation(i)== 0){

                    error(i) = -1.0*(target(i)/(epsilon) - (1.0-target(i))/(1.0-output_activation(i)));
                }
                else if(output_activation(i)== 1){
                   error(i) = -1.0*(target(i)/(output_activation(i)) - (1.0-target(i))/(epsilon));
                }

                else{
                     error(i) = -1.0*(target(i)/(output_activation(i)) - (1.0-target(i))/(1.0-output_activation(i)));
                    }
            }           
            return error;
            break;
        default:
            std::cout<<"No such cost function! \n";
            exit(0);

    }
}



double ANN::predict(std::vector<double> features){
    std::shared_ptr<Node> current_layer = head;
    Eigen::VectorXd val_feature =  Eigen::Map<Eigen::VectorXd,Eigen::Aligned>(features.data(),features.size());
    current_layer->data = val_feature;
    forward_propagation();
    std::shared_ptr<Node> output_layer = tail;
    Eigen::VectorXd output_activation = output_layer->data;
    return output_activation(0);
}

void ANN::store_nn(){
        // Store NN as HDF5-File

   file.createGroup("/neural_network/");

    std::shared_ptr<Node> current_layer = head;
    int layer = 0;  // layer 
    Eigen::VectorXd biases;
    Eigen::MatrixXd Weights;
    std::string activ_function;
    // forward propogation
    while(current_layer != nullptr){
        if(layer == 0){
            // input layer
            current_layer = current_layer->next_node; // next layer
            layer++;
            continue;
        }
        Weights = current_layer->weight;
        biases = current_layer->bias;
        activ_function = current_layer->activation_function;
        H5Easy::dump(file,"/neural_network/layer_"+std::to_string(layer)+"/weight",Weights);
        H5Easy::dump(file,"/neural_network/layer_"+std::to_string(layer)+"/bias",biases);
        auto group = file.getGroup("/neural_network/layer_"+std::to_string(layer));
        group.createAttribute("activation_function",activ_function);


        current_layer = current_layer->next_node;     // next layer
        layer++;
    }
}

double ANN::regularization_cost(){
    std::shared_ptr<Node> current_layer = tail; 
    Eigen::MatrixXd Weight;
    Eigen::VectorXd Bias;
    double l1_penalty = 0.0 ;
    double l2_penalty = 0.0 ;
    while(current_layer->prev_node.lock() != nullptr){
        l1_penalty += current_layer->weight.cwiseAbs().sum();
        l2_penalty += current_layer->weight.cwiseAbs2().sum();
        

        current_layer = current_layer->prev_node.lock();
    }
    return lambda_1*l1_penalty + lambda_2*l2_penalty;


}


double mean(const std::vector<double> & data_vec){
    double sum = 0.0;
    for(double val : data_vec){
        sum += val;
        }
    return sum/ (double) data_vec.size();
}

double standard_deviation(const std::vector<double> & data_vec){
    double mean_val = mean(data_vec);
    double sum = 0.0;
    for(double val : data_vec){
        sum += std::pow(val-mean_val,2);
    }
    return std::sqrt(sum/((double) data_vec.size() -1.0));
}

std::vector<double> norm(const std::vector<double> & data){
    double mean_val = mean(data);
    double std_val = standard_deviation(data);
    std::vector<double> normalised_data;
    for(double val : data){
        normalised_data.push_back((val-mean_val)/std_val);
        }
    return normalised_data;
}

void normalise_data(std::vector<std::vector<double>> & data){
    // Normalise data set
    std::vector<double> temp_data;
    int N = data.size();
    int L = data[0].size();
    for(int i = 1; i < L; i++){  // Skip Class in data
        for(int j = 0; j < N; j++){
            temp_data.push_back(data[j][i]);
        }
        temp_data = norm(temp_data);

        for(int j = 0; j < N; j++){
            data[j][i] = temp_data[j];
        }
        temp_data.clear();
        }
}

void GetUserParam( int argc, char *argv[], double & learning_rate, int & batch_size, int & epoch){

    // Get Parameters form user, like learning rate, batch size, epoch
/* Variablen: */
    int i;
    char* endptr;
    const char usage[] = 
        "parameters [-n <Learning rate> -b <Batch size> -e <Epoch>]";
    const char error_message[] =
        "# FEHLER(GetuserParam): falsche Option: ";

    if (argc>1) { /* falls es ueberhaupt Parameter gibt ... */
        for (i=1; i<argc; i++){
            /* parameter 2 Charakter lang und sollte mit '-' anfaengen ... */
            if ( (strlen(argv[i])==2) && (argv[i][0] == '-') ) { 
                switch (argv[i][1]) { 
                    case 'n':
                        learning_rate = std::strtod( argv[++i], &endptr);
                        if ( (!isspace(*endptr) && (*endptr) != 0) ) {
                            std::cout << error_message << std::endl << usage << std::endl;
                            exit(1);
                        }
                        break;
                    case 'b':
                        batch_size =(int) strtod( argv[++i], &endptr);
                        if ( (!isspace(*endptr) && (*endptr) != 0) ) {
                            std::cout << error_message << std::endl << usage << std::endl;
                            exit(1);
                        }
                        break;
                    case 'e':
                        epoch = (int) strtod( argv[++i], &endptr);
                        if ( (!isspace(*endptr) && (*endptr) != 0) ) {
                            std::cout << error_message << std::endl << usage << std::endl;
                            exit(1);
                        }
                        break;
                    default:
                        std::cout << error_message << std::endl << usage << std::endl;
                        exit(1);
                }
            } else {
                std::cout << error_message << std::endl << usage << std::endl;
                exit(1);
            } /* end of: if-then-else */
        } /* end-of: for */ 
    } /* end-of: if */

}