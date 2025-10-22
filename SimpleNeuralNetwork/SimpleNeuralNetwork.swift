//
//  SimpleNeuralNetwork.swift
//  SimpleNeuralNetwork
//
//  Created by Long Zhao on 2025/6/26.
//

import MLX
import MLXNN
import Foundation

class SimpleNeuralNetwork: Module {
    var fc1: Linear
    var fc2: Linear

    init(inputSize: Int, hiddenSize: Int, numClasses: Int) {
        fc1 = Linear(inputSize, hiddenSize)
        fc2 = Linear(hiddenSize, numClasses)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let flat = x.reshaped([x.shape[0], -1])
        return fc2(relu(fc1(flat)))
    }
}
