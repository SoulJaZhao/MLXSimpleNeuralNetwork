//
//  ContentView.swift
//  SimpleNeuralNetwork
//
//  Created by Long Zhao on 2025/6/26.
//

import SwiftUI

struct ContentView: View {
    @StateObject var vm = TrainViewModel()
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("MNIST Training")
                .font(.title2)
                .bold()
                .padding(.top, 8)

            ProgressView(value: vm.progress)
                .padding(.vertical, 4)

            HStack {
                Text("Epoch: \(vm.currentEpoch)/\(vm.totalEpoch)")
                Spacer()
                Text("Step: \(vm.currentStep)/\(vm.stepsPerEpoch)")
            }

            Text("Current Loss: \(String(format: "%.5f", vm.loss))")
            Text("Test Accuracy: \(String(format: "%.2f", vm.accuracy * 100))%")

            HStack {
                Button("Start Training") {
                    Task { await vm.train() }
                }
                .disabled(vm.isTraining)
                .padding(.trailing, 10)

                if vm.isTraining {
                    ProgressView()
                        .scaleEffect(0.7)
                }
            }
            .padding(.bottom, 8)

            Text("Training Log:")
                .font(.headline)
                .padding(.bottom, 2)

            ScrollView {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(vm.messages, id: \.self) { msg in
                        Text(msg)
                            .font(.system(size: 13, weight: .regular, design: .monospaced))
                            .foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
            .frame(maxHeight: 200)
        }
        .padding()
    }
}


#Preview {
    ContentView()
}
