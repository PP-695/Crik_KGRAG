CREATE CONSTRAINT player_unique IF NOT EXISTS
  FOR (p:Player) REQUIRE p.name IS UNIQUE;

CREATE CONSTRAINT match_unique IF NOT EXISTS
  FOR (m:Match) REQUIRE m.match_id IS UNIQUE;

CREATE CONSTRAINT team_unique IF NOT EXISTS
  FOR (t:Team) REQUIRE t.name IS UNIQUE;

CREATE CONSTRAINT venue_unique IF NOT EXISTS
  FOR (v:Venue) REQUIRE v.name IS UNIQUE;

CREATE CONSTRAINT season_unique IF NOT EXISTS
  FOR (s:Season) REQUIRE s.year IS UNIQUE;

CREATE CONSTRAINT user_unique IF NOT EXISTS
  FOR (u:User) REQUIRE u.user_id IS UNIQUE;

CREATE FULLTEXT INDEX player_bio_fulltext IF NOT EXISTS
  FOR (p:Player) ON EACH [p.name, p.bio];

CREATE INDEX match_date IF NOT EXISTS
  FOR (m:Match) ON (m.date);
