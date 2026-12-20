#ifndef EXAMM_SUM_NODE_HXX
#define EXAMM_SUM_NODE_HXX

#include <vector>
using std::vector;

#include "rnn_node.hxx"

class SUM_Node : public RNN_Node {
   public:
    // constructor for hidden nodes
    SUM_Node(int32_t _innovation_number, int32_t _layer_type, double _depth);

    // Named outputs use the same linear activation and learnable bias as hidden sums.
    SUM_Node(int32_t innovation_number, double depth, const string& parameter_name);

    ~SUM_Node();

    virtual double activation_function(double input) override;
    virtual double derivative_function(double input) override;
    virtual RNN_Node_Interface* copy() const override;
};

#endif
