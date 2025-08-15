# Digit Recognizer

This project is a simple Java-based digit recognition program that uses deep learning to classify handwritten digits from the MNIST dataset. It leverages the Deeplearning4j and ND4J libraries to build, train, and evaluate a neural network.

## Features
- Loads and preprocesses the MNIST dataset
- Builds a neural network using Deeplearning4j
- Trains the model on handwritten digit images
- Evaluates the model's accuracy on test data

## Requirements
- Java 8 or higher
- Maven
- Deeplearning4j and ND4J dependencies (see `pom.xml`)

## Getting Started

1. **Clone the repository:**
   ```sh
   git clone https://github.com/yourusername/digitrecog.git
   cd digitrecog
   ```

2. **Build the project with Maven:**
   ```sh
   mvn clean install
   ```

3. **Run the program:**
   ```sh
   mvn exec:java -Dexec.mainClass=DigitRecognizer
   ```

## Project Structure
```
digitrecog/
├── pom.xml
├── .gitignore
├── README.md
└── src/
    └── main/
        └── java/
            ├── DigitRecognizer.java
            └── NetworkBuilder.java
```

## Main Classes
- `DigitRecognizer.java`: Loads data, builds and trains the neural network, and evaluates the model.
- `NetworkBuilder.java`: Configures the neural network architecture.

## License
This project is for learning purposes. You are free to use and modify it.
