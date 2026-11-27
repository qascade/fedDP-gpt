import copy

from dp import dp_train_steps
from feddf import distill
from train import evaluate, save_resume, train_steps


def average(states, sizes):
    total = sum(sizes)
    avg = {}
    for key in states[0]:
        avg[key] = sum(state[key] * (size / total) for state, size in zip(states, sizes))
    return avg


def run_federated(global_model, client_data, test_data, rounds, local_steps, lr, device,
                  server_data=None, distill_steps=0, distill_lr=1e-3, temperature=2.0,
                  client_windows=None, noises=None,
                  start_round=0, history=None, best_state=None, resume_file=None, debug=False):
    sizes = [len(data) for data in client_data]
    history = history or []

    for r in range(start_round, rounds):
        client_models = []
        for k, data in enumerate(client_data):
            model = copy.deepcopy(global_model)
            if noises is None:
                local_loss = train_steps(model, data, local_steps, lr, device)
                if debug:
                    print(f"  client {k} last local loss {local_loss:.3f}")
            else:
                dp_train_steps(model, client_windows[k], local_steps, lr, noises[k], device)
            client_models.append(model)

        states = [model.state_dict() for model in client_models]
        global_model.load_state_dict(average(states, sizes))

        if distill_steps > 0:
            kd_loss = distill(global_model, client_models, server_data, distill_steps, distill_lr, temperature, device)
            if debug:
                print(f"  distillation loss {kd_loss:.4f}")

        loss = evaluate(global_model, test_data, device)
        history.append(loss)
        if loss == min(history):
            best_state = copy.deepcopy(global_model.state_dict())
        print(f"round {r + 1:2d}  test loss {loss:.4f}", flush=True)
        if resume_file:
            save_resume(resume_file, global_model, r, history, best_state)

    return history, best_state
