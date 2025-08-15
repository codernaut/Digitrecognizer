import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

public class NetworkBuilder {

    public MultiLayerConfiguration buildConfig() {
        final int numRows = 28;
        final int numColumns = 28;
        int outputNum = 10; // The 10 digits

        return new NeuralNetConfiguration.Builder()
                .seed(123) // A random seed for reproducible results
                .updater(new Adam()) // A standard algorithm to help the network learn
                .list()
                .layer(new DenseLayer.Builder()
                        .nIn(numRows * numColumns) // 784 inputs
                        .nOut(128)               // 128 neurons in this hidden layer
                        .activation(Activation.RELU)
                        .build())
                .layer(new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                        .nIn(128)                // Takes input from the hidden layer
                        .nOut(outputNum)         // 10 output neurons
                        .activation(Activation.SOFTMAX)
                        .build())
                .build();
    }
}
