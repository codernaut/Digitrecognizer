import org.deeplearning4j.datasets.iterator.impl.MnistDataSetIterator;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;

import java.io.IOException;

public class DigitRecognizer {

    public static void main(String[] args) throws IOException {
        int batchSize = 64; // How many images to look at at a time
        int nEpochs = 1;    // How many times to go through the entire dataset

        // --- Step 1: Load the MNIST Data ---
        System.out.println("Loading data....");
        DataSetIterator mnistTrain = new MnistDataSetIterator(batchSize, true, 12345);
        DataSetIterator mnistTest = new MnistDataSetIterator(batchSize, false, 12345);

        // --- Step 2: Build and Initialize the Network ---
        System.out.println("Building model....");
        NetworkBuilder builder = new NetworkBuilder();
        MultiLayerNetwork model = new MultiLayerNetwork(builder.buildConfig());
        model.init();
        model.setListeners(new ScoreIterationListener(100)); // Print score every 100 batches

        // --- Step 3: Train the Network ---
        System.out.println("Training model....");
        model.fit(mnistTrain, nEpochs);

        // --- Step 4: Evaluate the Network ---
        System.out.println("Evaluating model....");
        Evaluation eval = model.evaluate(mnistTest);
        System.out.println(eval.stats());

        System.out.println("****************Example finished********************");
    }
}
