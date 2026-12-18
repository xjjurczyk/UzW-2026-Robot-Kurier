from src.env import CourierEnv


def test_out_of_bounds():
    env = CourierEnv()
    env.reset()
    state, reward, done, info = env.step(0)
    assert state[0] == 0 and state[1] == 0
    assert state[2] == env.max_energy - 1
    assert reward == -1
    assert not done


def test_invalid_action():
    env = CourierEnv()
    env.reset()
    try:
        env.step(99)
        assert False
    except ValueError:
        assert True


def test_out_of_energy():
    env = CourierEnv(max_energy=2)
    env.reset()
    env.step(3)
    state, reward, done, info = env.step(3)
    assert state[2] == 0
    assert reward == -100
    assert done
    assert info["result"] == "out_of_energy"


def test_trap():
    grid = [
        [0, 2],
        [4, 5],
    ]
    env = CourierEnv(grid=grid, start_pos=(0, 0), max_energy=10)
    env.reset()
    state, reward, done, info = env.step(3)
    assert reward == -100
    assert done
    assert info["result"] == "trap"


def test_goal_with_package():
    grid = [
        [0, 4],
        [0, 5],
    ]
    env = CourierEnv(grid=grid, start_pos=(0, 0), max_energy=10)
    env.reset()
    state, reward, done, info = env.step(3)
    assert state[3] == 1
    assert reward == 10
    assert not done

    state, reward, done, info = env.step(1)
    assert reward == 100
    assert done
    assert info["result"] == "success"


if __name__ == "__main__":
    test_out_of_bounds()
    test_invalid_action()
    test_out_of_energy()
    test_trap()
    test_goal_with_package()
    print("Wszystkie testy przypadkow brzegowych przeszly pomyslnie.")