MATCH (n)
RETURN labels(n)[0] AS label, count(n) AS count
ORDER BY count DESC;

MATCH ()-[r]->()
RETURN type(r) AS relationship, count(r) AS count
ORDER BY count DESC;

MATCH (p:Player)-[b:BATTED_IN]->(:Match)
RETURN p.name AS player, sum(b.runs) AS total_runs
ORDER BY total_runs DESC
LIMIT 10;

MATCH (p:Player)-[bw:BOWLED_IN]->(:Match)
RETURN p.name AS player, sum(bw.wickets) AS wickets
ORDER BY wickets DESC
LIMIT 10;

MATCH (p:Player)-[:PLAYED_FOR]->(t1:Team {name: 'Chennai Super Kings'}),
      (p)-[:PLAYED_FOR]->(t2:Team {name: 'Mumbai Indians'})
RETURN p.name AS player
ORDER BY player;
