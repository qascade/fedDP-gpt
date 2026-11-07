import copy

from train import evaluate, train_steps


def average(states):
    avg = {}
    for key in states[0]:
        avg[key] = sum(state[key] for state in states) / len(states)
    return avg


def run_federated(global_model, client_data, test_data, rounds, local_steps, lr, device):
    history = []
    for r in range(rounds):
        client_models = []
        for k, data in enumerate(client_data):
            model = copy.deepcopy(global_model)
            local_loss = train_steps(model, data, local_steps, lr, device)
            print(f"  client {k} loss {local_loss:.3f}")
            client_models.append(model)

        states = [model.state_dict() for model in client_models]
        global_model.load_state_dict(average(states))
        norm = sum(p.norm() ** 2 for p in global_model.parameters()) ** 0.5
        print("  global param norm", norm.item())

        loss = evaluate(global_model, test_data, device)
        history.append(loss)
        print(f"round {r + 1:2d}  test loss {loss:.4f}")
    return history
