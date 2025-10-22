//
//  TrainViewModel.swift
//  SimpleNeuralNetwork
//
//  Created by Long Zhao on 2025/6/26.
//

import Foundation
import MLX
import MLXNN
import MLXMNIST
import MLXOptimizers

@MainActor
class TrainViewModel: ObservableObject {
    @Published var messages: [String] = []
    @Published var progress: Float = 0
    @Published var isTraining: Bool = false
    @Published var accuracy: Float = 0
    @Published var currentEpoch: Int = 0
    @Published var totalEpoch: Int = 10
    @Published var currentStep: Int = 0
    @Published var stepsPerEpoch: Int = 0
    @Published var loss: Float = 0

    private(set) var model = SimpleNeuralNetwork(inputSize: 28*28, hiddenSize: 128, numClasses: 10)
    private var optimizer: SGD?
    private var data: [FileKind: MLXArray] = [:]

    func prepareData() async throws {
        messages.append("Downloading FashionMNIST dataset...")
        // download & load the training data
        let url = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
        try await download(into: url)
        data = try load(from: url)
        messages.append("Dataset loaded.")
    }

    func train(batchSize: Int = 128, learningRate: Float = 0.05) async {
        guard !isTraining else { return }
        isTraining = true
        messages = ["Training started..."]
        progress = 0
        accuracy = 0
        currentEpoch = 0
        loss = 0

        if data.isEmpty {
            do {
                try await prepareData()
            } catch {
                messages.append("Dataset loading failed: \(error)")
                isTraining = false
                return
            }
        }
        let trainImages = data[.init(.training, .images)]!
        let trainLabels = data[.init(.training, .labels)]!
        let testImages = data[.init(.test, .images)]!
        let testLabels = data[.init(.test, .labels)]!
        
        eval(model.parameters())

        // the training loop
        optimizer = SGD(learningRate: learningRate)
        MLXRandom.seed(0)
        var generator: RandomNumberGenerator = SplitMix64(seed: 0)

        stepsPerEpoch = trainImages.shape[0] / batchSize
        let totalSteps = totalEpoch * stepsPerEpoch
        let valueAndGrad = valueAndGrad(model: model) { [weak self] module, x, y in
            guard let self = self else { return MLXArray(0) }
            return crossEntropy(logits: self.model(x), targets: y, reduction: .mean)
        }

        for epoch in 1...totalEpoch {
            let startTime = Date.timeIntervalSinceReferenceDate
            var epochLoss: Float = 0
            var step = 0
            currentEpoch = epoch

            for (x, y) in iterateBatches(batchSize: batchSize, x: trainImages, y: trainLabels, using: &generator) {
                // loss and gradients
                let (lossValue, grads) = valueAndGrad(model, x, y)
                
                // use SGD to update the weights
                optimizer?.update(model: model, gradients: grads)
                epochLoss += lossValue.item(Float.self)
                loss = lossValue.item(Float.self)
                step += 1
                currentStep = step
                progress = Float((epoch-1) * stepsPerEpoch + step) / Float(totalSteps)

                if step % 10 == 0 {
                    await MainActor.run {
                        messages.append("Epoch \(epoch) Step \(step): Loss \(loss)")
                    }
                }
                // eval the parameters so the next iteration is independent
                eval(model, optimizer!)
            }
            let endTime = Date.timeIntervalSinceReferenceDate
            
            // calculate test accuracy
            let acc = mean(argMax(model(testImages), axis: 1) .== testLabels).item(Float.self)
            accuracy = acc
            await MainActor.run {
                messages.append("""
                Epoch \(epoch) finished. Avg Loss: \(epochLoss/Float(step)), Test accuracy: \(acc)
                Time: \((endTime - startTime).formatted())
                """)
            }
        }
        isTraining = false
        progress = 1.0
        messages.append("Training completed.")
    }

    func predict(image: MLXArray, model: SimpleNeuralNetwork) -> Int {
        let logits = model(image)
        let pred = argMax(logits)
        return pred.item(Int.self)
    }
}

