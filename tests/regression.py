"""Small regression cases. No tournament files required."""
from unittest.mock import patch
import numpy as np
import pandas as pd
import networkx as nx
from fuzzy_system import motor, rules
from metric_calculator import pass_graph
import common


def check_rules():
    state = np.array([[.2083333333333333, -.0104166666666666, 0., 15., 38., 0., 0., 1., 0., 0.],
                      [.35, -.1, 0., 5., 25., 0., 0., 1., 0., 0.]])
    off, base, fires = motor.calculate(state)
    assert np.allclose(off, [94.16666667, 65]), off
    assert not fires[1].any() and base[1] == 0
    state[0, 2] = 1
    on, adj, active, guarded = motor.calculate(state, trace=True)
    assert guarded.tolist() == [True, False]
    assert adj[0] == base[0] and on[0] == off[0] and active[0, 3] > 0
    key = next(k for k in rules.calculate_atomic.__code__.co_consts
               if isinstance(k, str) and k.startswith('playerank_'))
    score, modifier, explanation, _ = rules.calculate_atomic({
        key: state[0, 0], 'momentum_rate': state[0, 1], 'card_y_f': 1,
        'minutes_played': 15, 'player_age': 38, 'is_Defender_f': 1})
    assert np.isclose(score, on[0]) and np.isclose(modifier, adj[0])
    assert 'safeguard' in explanation
    grid = np.array([[p, d, 0, m, 30, 0, 0, 1, 0, 0]
                     for p in (.15, .3, .35, .6, .9) for d in (-.1, 0, .1) for m in (5, 65, 90)])
    for drop in ((), ('Momentum',), ('Momentum', 'Min_')):
        plain = motor.calculate(grid, drop)
        booked = grid.copy()
        booked[:, 2] = 1
        card = motor.calculate(booked, drop)
        assert (card[1] >= plain[1]).all() and (card[0] >= plain[0]).all()


def check_events():
    with patch.object(common, 'roster_data', return_value=(pd.DataFrame(), pd.DataFrame(columns=['wyId']))):
        from metric_calculator import replay
    events = pd.DataFrame(dict(matchId=1, teamId=1, playerId=[1, 1, 2, 3, 4, 5],
                               eventName='Pass', subEventName='Simple pass', matchPeriod='1H',
                               eventSec=[1, 1, 1, 2, 3, 4], id=[11, 11, 12, 13, 14, 15],
                               tags=[str([{'id': k}]) for k in [1801, 1801, 1802, 1801, 1802, 1802]]))
    released = replay.release(events, True)
    assert len(released) == 5
    table = replay.kernel(released, 'ordered').set_index('playerId')
    assert table.linear.loc[1] > 0
    events.loc[events.id == 12, 'subEventName'] = 'Smart pass'
    comparison = replay.kernel(replay.release(events, True), 'ordered').set_index('playerId')
    pd.testing.assert_frame_equal(table, comparison)
    assert table.net.loc[2] > 0 and table.net.loc[5] == 0, table
    assert np.isclose(table.pagerank.sum(), 1)
    technical = .8 * table.linear + .2 * table.g
    assert np.allclose(table.net, table.pagerank * max(technical.sum(), 0))
    assert np.allclose(table.raw, .75 * technical + .25 * table.net)
    events.tags = '[{"id":1802}]'
    missed = replay.kernel(replay.release(events, True), 'ordered')
    assert (missed.raw == 0).all()
    assert np.allclose(missed.pagerank, .2) and (missed.net == 0).all()
    cycle = nx.DiGraph([(1, 2), (2, 1)])
    assert np.allclose(list(pass_graph.weighted_pagerank(cycle).values()), 0.5)
    chain = nx.DiGraph([(1, 2), (2, 3), (4, 5)])
    centrality = pass_graph.weighted_pagerank(chain)
    assert centrality[3] > centrality[2] > centrality[1] > 0


def check_allocation():
    # Independent match, team and time groups, including a negative contribution.
    index = pd.MultiIndex.from_tuples(
        [(1, 1, 1, 0), (1, 1, 2, 0), (1, 1, 3, 0), (1, 2, 4, 0),
         (1, 1, 1, 1), (2, 1, 1, 0)],
        names=['matchId', 'teamId', 'playerId', 'intervalo'])
    technical = pd.Series([3., 12., -2., 5., 0., -1.], index=index)
    shares = pd.Series([.2, .5, .3, 1., 1., 1.], index=index)
    network = pass_graph.scaled_network(technical, shares)
    assert np.allclose(network, [2.6, 6.5, 3.9, 5, 0, 0])
    assert np.isclose(.25 * network.iloc[0], .65)
    assert np.isclose(.75 * technical.iloc[0] + .25 * network.iloc[0], 2.90)
    # A negative net window cancels the network term for every teammate.
    technical.iloc[:3] = [3., 2., -6.]
    cancelled = pass_graph.scaled_network(technical, shares)
    assert np.array_equal(cancelled.iloc[:3], [0., 0., 0.])
    assert np.isclose(cancelled.iloc[3], 5.)
    assert np.allclose((.75 * technical + .25 * cancelled).iloc[:3], [2.25, 1.5, -4.5])
    with np.testing.assert_raises(ArithmeticError):
        pass_graph.scaled_network(technical, shares * .5)


def check_pagerank():
    # Asymmetric strongly connected graph, disconnected components, dangling nodes.
    for edges in ([(1, 2, 6), (1, 3, 1), (2, 1, 1), (3, 1, 1)],
                  [(1, 2, 6), (1, 3, 1), (4, 5, 2)], []):
        graph = nx.DiGraph()
        graph.add_nodes_from(range(1, 6) if len(edges) != 4 else range(1, 4))
        graph.add_weighted_edges_from(edges)
        actual = pass_graph.weighted_pagerank(graph)
        reference = nx.pagerank(graph, alpha=.85, weight='weight', tol=1e-14, max_iter=1000)
        assert abs(sum(actual.values()) - 1) < 1e-12
        assert min(actual.values()) > 0
        assert all(abs(actual[k] - reference[k]) < 1e-12 for k in graph)
        if edges:
            assert actual[2] > actual[3]
    assert pass_graph.weighted_pagerank(nx.DiGraph()) == {}
    with np.testing.assert_raises(ValueError):
        pass_graph.weighted_pagerank(nx.DiGraph([(1, 2, {'weight': np.nan})]))


if __name__ == '__main__':
    check_rules()
    check_events()
    check_allocation()
    check_pagerank()
    print('Regression checks passed.')


