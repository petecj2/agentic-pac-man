"""The agent registry: one place that knows every policy and whether it can run.

Agents register themselves with a factory rather than an instance, so each episode
gets a fresh one with its own seed - a policy that carried state between episodes
would quietly correlate runs that are supposed to be independent.

Planned-but-unwritten policies are registered too, with ``planned=True`` and no
factory. That keeps the intended ladder visible in ``pacman-agent agents`` instead
of living only in a design document.
"""

from __future__ import annotations

from collections.abc import Callable

from .base import Agent, AgentSpec, Capability, Trigger

#: Factories take a seed and return a fresh agent.
Factory = Callable[[int], Agent]

_SPECS: dict[str, AgentSpec] = {}
_FACTORIES: dict[str, Factory] = {}


class UnknownAgent(KeyError):
    pass


class AgentUnavailable(RuntimeError):
    """Registered, but its capability requirements are not met yet."""


def register(spec: AgentSpec, factory: Factory | None = None) -> None:
    if spec.name in _SPECS:
        raise ValueError(f"agent {spec.name!r} is already registered")
    if factory is None and not spec.planned:
        raise ValueError(f"agent {spec.name!r} needs a factory unless it is planned")
    _SPECS[spec.name] = spec
    if factory is not None:
        _FACTORIES[spec.name] = factory


def specs() -> list[AgentSpec]:
    """Every registered policy, ordered by tier then name."""
    return sorted(_SPECS.values(), key=lambda s: (s.tier, s.name))


def runnable_names() -> list[str]:
    return [s.name for s in specs() if s.runnable]


def get(name: str) -> AgentSpec:
    try:
        return _SPECS[name]
    except KeyError as exc:
        known = ", ".join(sorted(_SPECS)) or "(none)"
        raise UnknownAgent(f"unknown agent {name!r}; registered: {known}") from exc


def create(name: str, seed: int) -> Agent:
    """Build a fresh agent, refusing clearly if its requirements are unmet."""
    spec = get(name)
    if not spec.runnable:
        raise AgentUnavailable(f"agent {name!r} cannot run: {spec.why_not()}")
    return _FACTORIES[name](seed)


def format_table() -> str:
    """The capability ladder, for `pacman-agent agents`."""
    rows = specs()
    width = max((len(s.name) for s in rows), default=4)
    lines = [
        f"{'agent'.ljust(width)}  {'status':<13} {'asked':<15} requires",
        f"{'-' * width}  {'-' * 13} {'-' * 15} {'-' * 32}",
    ]
    for spec in rows:
        requires = ", ".join(sorted(c.value for c in spec.requires)) or "nothing"
        status = "ready" if spec.runnable else "unavailable"
        lines.append(
            f"{spec.name.ljust(width)}  {status:<13} {spec.trigger.value:<15} {requires}"
        )
    lines.append("")
    for spec in rows:
        lines.append(f"{spec.name}: {spec.summary}")
        if not spec.runnable:
            lines.append(f"  blocked: {spec.why_not()}")
    return "\n".join(lines)


def _register_builtins() -> None:
    """Import-and-register every built-in policy, plus the planned ladder.

    Imported lazily inside the function to keep the module import graph acyclic:
    the policies import from .base, and .base must not depend on the registry.
    """
    from .dot_seeker import DotSeekerAgent
    from .ghost_aware import GhostAwareAgent
    from .ghost_aware_frightened import GhostAwareFrightenedAgent
    from .jev import JevAgent
    from .jev_composite import JevCompositeAgent
    from .jev_offense import JevOffenseAgent
    from .code_planner import CodePlannerAgent
    from .haiku_planner import HaikuPlannerAgent
    from .jev_planner import (ENDGAME_PLANNER_FILE, LOOKAHEAD_DEPTH, RISK_ENDGAME_PLANNER_FILE,
                              RISK_PLANNER_FILE, THROTTLE_DELAY_S, JevPlannerAgent,
                              load_planner)
    from .llm_stateless import (
        BOARD_PROMPT,
        EXAMPLES_PROMPT,
        STRATEGY_PROMPT,
        TERSE_PROMPT,
        LlmStatelessAgent,
    )
    from .random_intersection import RandomIntersectionAgent
    from .random_walk import RandomWalkAgent

    register(
        AgentSpec(
            name="random-walk",
            tier=0,
            summary=(
                "Picks a uniformly random direction every N frames, avoiding "
                "immediate reversals. Sees nothing at all - no walls, dots or "
                "ghosts - and relies on Pac-Man ignoring impossible turns."
            ),
        ),
        lambda seed: RandomWalkAgent(seed=seed),
    )

    register(
        AgentSpec(
            name="random-intersection",
            tier=1,
            summary=(
                "The policy DESIGN.md specifies: at genuine decision points, choose "
                "uniformly among legal moves, excluding reversal unless forced. "
                "Knows the maze; still blind to dots and ghosts."
            ),
            requires=frozenset({Capability.POSITION, Capability.MAZE}),
            trigger=Trigger.DECISION_POINT,
            # It reads legal_moves, so a wall choice would be a bug worth
            # catching rather than a pre-turn worth allowing.
            strict_moves=True,
        ),
        lambda seed: RandomIntersectionAgent(seed=seed),
    )

    # The ladder ahead. Registered so it is visible and so each step has a
    # concrete definition of done, rather than only prose in DESIGN.md.
    register(
        AgentSpec(
            name="dot-seeker",
            tier=2,
            summary=(
                "Greedy: at each decision point, head towards the nearest remaining "
                "dot by shortest path through the maze. The first policy with an "
                "objective rather than a distribution. Still ignores ghosts."
            ),
            requires=frozenset({Capability.POSITION, Capability.MAZE, Capability.DOTS}),
            trigger=Trigger.DECISION_POINT,
            strict_moves=True,
        ),
        lambda seed: DotSeekerAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="ghost-aware",
            tier=3,
            summary=(
                "Dot-seeking with a danger penalty: moves near a ghost that can "
                "kill cost extra, and while the ghosts are frightened it chases "
                "the nearest one instead of avoiding it."
            ),
            requires=frozenset(
                {
                    Capability.POSITION,
                    Capability.MAZE,
                    Capability.DOTS,
                    Capability.GHOSTS,
                }
            ),
            # At decision points, which is measured better and was not what this
            # originally shipped as. Five games suggested every_frame was worth
            # +15%; 220 games say the opposite - sparse 4262 against dense 3571,
            # a gap of +691 [+383, +998]. Re-deciding every frame makes Pac-Man
            # dither: he changes his mind faster than he can act on it, which
            # shows up as turn_accepted falling from 100% to ~92%.
            trigger=Trigger.DECISION_POINT,
            strict_moves=True,
        ),
        lambda seed: GhostAwareAgent(seed=seed),
    )

    register(
        AgentSpec(
            name="ghost-aware-dense",
            tier=3,
            summary=(
                "An ablation, not a rung: ghost-aware asked every frame instead "
                "of at decision points. Kept because it documents a real finding "
                "- being asked more often makes it measurably worse, by 691 "
                "points over 220 games, because it dithers."
            ),
            requires=frozenset(
                {
                    Capability.POSITION,
                    Capability.MAZE,
                    Capability.DOTS,
                    Capability.GHOSTS,
                }
            ),
            trigger=Trigger.EVERY_FRAME,
            strict_moves=True,
        ),
        lambda seed: GhostAwareAgent(seed=seed),
    )

    register(
        AgentSpec(
            name="ghost-aware-frightened",
            tier=4,
            summary=(
                "ghost-aware, but it disengages once the ghosts start flashing. "
                "The frightened window ends, and a ghost that un-freezes beside "
                "Pac-Man kills him; the flash is about three seconds of warning."
            ),
            requires=frozenset(
                {
                    Capability.POSITION,
                    Capability.MAZE,
                    Capability.DOTS,
                    Capability.GHOSTS,
                }
            ),
            # Same trigger as ghost-aware, for the same measured reason.
            trigger=Trigger.DECISION_POINT,
            strict_moves=True,
        ),
        lambda seed: GhostAwareFrightenedAgent(seed=seed),
    )
    llm_requires = frozenset(
        {
            Capability.POSITION,
            Capability.MAZE,
            Capability.DOTS,
            Capability.GHOSTS,
            Capability.SCORE,
            Capability.MODE,
        }
    )
    register(
        AgentSpec(
            name="llm-stateless",
            tier=5,
            summary=(
                "A local Ollama model given the board as JSON and asked for a "
                "direction. No memory between decisions."
            ),
            requires=llm_requires,
            # Mandatory rather than an optimisation: the ladder runs in real time,
            # so each call costs game time. At ~50 ms that is a third of a tile of
            # slip per junction; asking 60 times a second would cost 20 tiles a
            # second and there would be no game left to play.
            trigger=Trigger.DECISION_POINT,
            # Not strict: holding into a wall is how pre-turning works, and
            # refusing it silently improved tier 0 once already. Off-menu answers
            # are counted on the agent instead.
            strict_moves=False,
        ),
        lambda seed: LlmStatelessAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="llm-stateless-strategy",
            tier=5,
            summary=(
                "llm-stateless with Pac-Man strategy appended to the prompt - "
                "ghost avoidance, hunting while blue, disengaging on the flash. "
                "The A/B against llm-stateless asks whether a model derives "
                "strategy from the rules or has to be told."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: LlmStatelessAgent(
            seed=seed,
            prompt_file=STRATEGY_PROMPT,
            name="llm-stateless-strategy",
        ),
    )
    register(
        AgentSpec(
            name="llm-stateless-board",
            tier=5,
            summary=(
                "llm-stateless-strategy plus the whole 28x32 board as ASCII every "
                "decision, with the legend documented in the prompt. The first rung "
                "that can see where the dots are."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: LlmStatelessAgent(
            seed=seed,
            prompt_file=BOARD_PROMPT,
            name="llm-stateless-board",
            send_board=True,
        ),
    )
    register(
        AgentSpec(
            name="llm-stateless-examples",
            tier=5,
            summary=(
                "The board prompt plus four worked one-word examples. On Haiku it "
                "answers in 4 output tokens at ~580 ms and has scored 1,060 and "
                "2,000 on one seed - the spread is why neither number is a result."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: LlmStatelessAgent(
            seed=seed, prompt_file=EXAMPLES_PROMPT,
            name="llm-stateless-examples", send_board=True,
        ),
    )
    register(
        AgentSpec(
            name="llm-stateless-terse",
            tier=5,
            summary=(
                "Board, examples, and ghost-aware's procedure together, with the "
                "measured-wrong Manhattan instruction removed. The procedure alone "
                "made Haiku narrate 417 tokens of arithmetic; the examples bring it "
                "back to 4."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: LlmStatelessAgent(
            seed=seed, prompt_file=TERSE_PROMPT,
            name="llm-stateless-terse", send_board=True,
        ),
    )
    register(
        AgentSpec(
            name="jev-board",
            tier=5,
            summary=(
                "A decision model rather than a language model: Jev takes the board "
                "as state and returns a typed choice with probabilities and a "
                "confidence, so there is no prose to parse and no token cap to get "
                "wrong. Measured at 179 ms a decision."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="jev-composite",
            tier=5,
            summary=(
                "Jev doing perception and this project doing the arithmetic: two "
                "atomic score questions per legal direction - how dangerous, how "
                "much food - combined with weights in code. TypeSafe's composite "
                "scoring pattern, because one broad question 'hides several "
                "judgments behind one answer'. A hybrid, not a model playing alone."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevCompositeAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="jev-offense",
            tier=5,
            summary=(
                "jev-composite plus the offensive half of the game: prey and "
                "energizer as their own scored dimensions, and weights that switch "
                "by mode. The earlier question set folded a 1,600-point ghost and a "
                "10-point dot into one scale, so it could only flee or graze."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevOffenseAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="jev-planner",
            tier=6,
            summary=(
                "The first agent with a plan. Jev chooses a tactical goal - clear a "
                "region, take an energizer, hunt, escape - from exact numbers and a "
                "measured conditional prior; ghost-aware's breadth-first routing "
                "and danger penalty execute it. Deliberation is affordable because "
                "it happens per plan, not per junction."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevPlannerAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="jev-planner-throttled",
            tier=6,
            summary=(
                "jev-planner with ~0.72 s added to every plan call, calibrated so "
                "its request-to-adoption lag matches haiku-planner's at every "
                "quantile. Separates 'Haiku chooses "
                "worse' from 'Haiku is slower': if this falls to Haiku's score the "
                "gap is latency, if it holds it is judgement."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevPlannerAgent(seed=seed, name="jev-planner-throttled",
                                     plan_delay_s=THROTTLE_DELAY_S),
    )
    register(
        AgentSpec(
            name="jev-endgame-tactics",
            tier=6,
            summary=(
                "jev-planner-tactics with an endgame rule in Jev's prompt: once "
                "finish_level is offered, prefer it to sweeping any quadrant of fewer "
                "than ~20 dots. Over 100 games Jev chose finish_level on 6% of endgame "
                "decisions to the ranking's 58%, and cleared level 1 in 37% of games "
                "to its 75%. jev-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevPlannerAgent(seed=seed, name="jev-endgame-tactics", race_check=True,
                                     planner=load_planner(ENDGAME_PLANNER_FILE)),
    )
    register(
        AgentSpec(
            name="jev-planner-tactics",
            tier=6,
            summary=(
                "jev-planner with the corridor race check - the same one-flag Tactical "
                "Loop change that took code-planner from 4,299 to 6,226. Asks whether a "
                "model still adds value over the hand-written ranking once the executor "
                "is good. jev-planner and code-planner-tactics are the controls."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        # Menus logged (play unchanged), so Jev's choices can be read against the
        # ranking's from the same menus. The 2026-10-07 run predates this.
        lambda seed: JevPlannerAgent(seed=seed, name="jev-planner-tactics", race_check=True,
                                     log_menu=True),
    )
    register(
        AgentSpec(
            name="jev-planner-no-escape",
            tier=6,
            summary=(
                "jev-planner-tactics with escape off the menu - the change that took "
                "code-planner-tactics to 6,565, its best mean. Under the ranking, escape "
                "held 12% of decisions while scoring little, and escape begun at threat "
                "onset died within 300 frames 43% of the time. Menus logged. "
                "jev-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevPlannerAgent(seed=seed, name="jev-planner-no-escape", race_check=True,
                                     log_menu=True, offer_escape=False),
    )
    register(
        AgentSpec(
            name="jev-planner-risk",
            tier=6,
            summary=(
                "jev-planner-no-escape given each goal's predicted death risk as a fact - "
                "the chance of dying within ~15 seconds if chosen, from a model fitted on "
                "13,615 recorded plans - with a prompt explaining it and the measured cost "
                "of always taking the safer goal. Jev's picks ran ~3 points riskier than "
                "the ranking's. jev-planner-no-escape is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevPlannerAgent(seed=seed, name="jev-planner-risk", race_check=True,
                                     log_menu=True, offer_escape=False, death_model="default",
                                     risk_facts=True, planner=load_planner(RISK_PLANNER_FILE)),
    )
    register(
        AgentSpec(
            name="jev-planner-risk-endgame",
            tier=6,
            summary=(
                "jev-planner-risk with the endgame rule from jev-endgame-tactics: prefer "
                "finish_level to sweeping small quadrants. Jev chose finish_level on 5% of "
                "plans against the ranking's 27%; the rule once moved its endgame share "
                "from 7% to 61%. jev-planner-risk is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: JevPlannerAgent(seed=seed, name="jev-planner-risk-endgame", race_check=True,
                                     log_menu=True, offer_escape=False, death_model="default",
                                     risk_facts=True,
                                     planner=load_planner(RISK_ENDGAME_PLANNER_FILE)),
    )
    register(
        AgentSpec(
            name="code-planner-tactics",
            tier=6,
            summary=(
                "code-planner with a smarter Tactical Loop and the planner untouched. "
                "First tactic: the corridor race - a move is charged if a killer can "
                "reach the far end of the corridor it commits to before Pac-Man can, "
                "which is how 14% of all planner deaths happened (one opening "
                "corridor, Pinky head-on). code-planner on the same seeds is the "
                "control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-tactics",
                                      race_check=True),
    )

    register(
        AgentSpec(
            name="code-planner-lookahead",
            tier=6,
            summary=(
                "code-planner-tactics plus a lookahead race: a move that wins its own "
                "corridor race is still charged if every onward corridor from its far "
                "end loses, searched three corridors deep. 86% of the tactics agent's "
                "deaths came fully trapped, 1-4 decisions after its last safe choice. "
                "code-planner-tactics on the same seeds is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-lookahead",
                                      race_check=True, lookahead=LOOKAHEAD_DEPTH),
    )

    for name, lookahead, what in (
        ("code-planner-graded", 0, "the corridor race scored by slack"),
        ("code-planner-graded-lookahead", LOOKAHEAD_DEPTH,
         "the lookahead race scored by slack (maximin over three onward corridors)"),
    ):
        register(
            AgentSpec(
                name=name,
                tier=6,
                summary=(
                    f"code-planner-tactics with {what}: charged in proportion to how "
                    f"far a move's slack falls short, not a fixed penalty, so when every "
                    f"option is dangerous the least dangerous still wins. The binary "
                    f"lookahead flagged every option at 26% of decisions. "
                    f"code-planner-tactics on the same seeds is the control."
                ),
                requires=llm_requires,
                trigger=Trigger.DECISION_POINT,
                strict_moves=False,
            ),
            (lambda n, k: lambda seed: CodePlannerAgent(
                seed=seed, name=n, race_check=True, lookahead=k, graded=True))(name, lookahead),
        )

    register(
        AgentSpec(
            name="code-planner-predict",
            tier=6,
            summary=(
                "code-planner-tactics with the corridor race run against predicted "
                "ghost paths: each killer rolled forward by the arcade targeting logic, "
                "its target following Pac-Man along the candidate route, two onward "
                "corridors deep; worst case kept for killers within four tiles. The "
                "model predicts 94% of ghost turns offline. code-planner-tactics on "
                "the same seeds is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-predict",
                                      race_check=True, predict=True),
    )

    register(
        AgentSpec(
            name="code-planner-hybrid",
            tier=6,
            summary=(
                "code-planner-tactics' worst-case corridor race, unchanged, plus a "
                "lookahead against predicted ghost paths: a move that wins its own race "
                "is still charged if a predicted ghost meets Pac-Man on it or on every "
                "continuation two corridors on. Prediction adds warnings and never "
                "removes one - code-planner-predict's misses came from trusting it to. "
                "code-planner-tactics on the same seeds is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-hybrid",
                                      race_check=True, predict_lookahead=True),
    )

    register(
        AgentSpec(
            name="code-planner-wide",
            tier=6,
            summary=(
                "code-planner-tactics with the killers GameView.threats cannot see: "
                "during a frightened window, ghosts already eaten and back out, and "
                "every ghost once the window flashes; and the ghost-house door while a "
                "lethal ghost is inside. Without it the router had no threat field for "
                "a whole window. code-planner-tactics on the same seeds is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-wide",
                                      race_check=True, wide_threats=True),
    )

    register(
        AgentSpec(
            name="code-planner-tunnel",
            tier=6,
            summary=(
                "code-planner-tactics plus the tunnel as an escape: while a closing, "
                "threatening killer is within six tiles and the tunnel within twelve, "
                "moves are pulled towards it, harder the closer the pursuer. Ghosts "
                "cross the tunnel at 0.55 speed; under pursuit, taking it was followed "
                "by no death in 25 cases. code-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-tunnel",
                                      race_check=True, tunnel_escape=True),
    )
    register(
        AgentSpec(
            name="code-planner-tunnel-8",
            tier=6,
            summary=(
                "code-planner-tunnel with the pull's reach cut from twelve tiles to "
                "eight. Over 100 games 91% of pull episodes never reached the tunnel, "
                "and those starting 5-8 tiles out that fell short were followed by "
                "death 25% of the time. code-planner-tunnel and code-planner-tactics "
                "are the controls."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-tunnel-8",
                                      race_check=True, tunnel_escape=True, tunnel_reach=8),
    )
    register(
        AgentSpec(
            name="code-planner-tunnel-race",
            tier=6,
            summary=(
                "code-planner-tunnel, pulling only towards a tunnel entrance Pac-Man "
                "wins the race to, and once pulled, holding that side until he is in, "
                "the race there is lost, or it is out of reach. 91% of the original "
                "pulls never reached the tunnel. code-planner-tunnel and "
                "code-planner-tactics are the controls."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-tunnel-race",
                                      race_check=True, tunnel_escape=True,
                                      tunnel_race=True),
    )
    register(
        AgentSpec(
            name="code-planner-escape-abort",
            tier=6,
            summary=(
                "code-planner-tactics, ending an escape once its move into the tunnel "
                "loses the race and not re-choosing one for ~2 seconds. 11 of 15 life-1 "
                "deaths in the bottom-left pocket were an escape that ran on after the "
                "tunnel was refused. code-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-escape-abort",
                                      race_check=True, escape_tunnel_abort=True),
    )
    register(
        AgentSpec(
            name="code-planner-escape-trailing",
            tier=6,
            summary=(
                "code-planner-tactics, not starting an escape from a pursuer that is only "
                "trailing - behind Pac-Man, beyond five tiles, making no new low. The "
                "bottom-left trap began with an escape from Blinky holding six tiles "
                "behind; no survivor escaped there. code-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-escape-trailing",
                                      race_check=True, escape_ignores_trailing=True),
    )
    register(
        AgentSpec(
            name="code-planner-escape-threat",
            tier=6,
            summary=(
                "code-planner-tactics with the escape rule's distance taken from the "
                "nearest threatening ghost, not the nearest ghost: the rule licensed "
                "escapes on one ghost's distance and another's threat. "
                "code-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-escape-threat",
                                      race_check=True, escape_same_ghost=True),
    )
    register(
        AgentSpec(
            name="code-planner-endgame-energizer",
            tier=6,
            summary=(
                "code-planner-tactics spending its remaining energizers in the endgame: "
                "once finish_level is offered, a near energizer outranks it while no "
                "window is open and at most two ghosts are housed. The ranking reached every "
                "endgame with 1-4 energizers left and could never choose one there. "
                "code-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-endgame-energizer",
                                      race_check=True, endgame_energizers=True),
    )
    register(
        AgentSpec(
            name="code-planner-scatter",
            tier=6,
            summary=(
                "code-planner-tactics timing the top-right quadrant to scatter: while a "
                "scatter phase has time left, clearing it is worth twice as much. Deaths "
                "there run 0.86 per 100 decisions in scatter against 1.41 in chase, but "
                "81% of its top-right decisions were in chase. code-planner-tactics is "
                "the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-scatter",
                                      race_check=True, scatter_timing=True),
    )
    register(
        AgentSpec(
            name="code-planner-menu",
            tier=6,
            summary=(
                "code-planner-tactics with every plan's whole menu logged - each goal on "
                "offer, its facts and the ranking's value, the choice and its "
                "probability, and the state (AGENT-LADDER 9.11, step 1). Plays exactly "
                "as code-planner-tactics; the logged control for the exploration arm."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-menu",
                                      race_check=True, log_menu=True),
    )
    register(
        AgentSpec(
            name="code-planner-explore",
            tier=6,
            summary=(
                "code-planner-menu with 20% of plans drawn at random - a goal kind, "
                "then a goal of that kind - and two candidate goals on the menu for "
                "the draw only: half-quadrants and energizer-then-sweep. A data-"
                "collection arm for AGENT-LADDER 9.11 step 2; its score is not a "
                "comparison."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-explore",
                                      race_check=True, log_menu=True, explore_rate=0.2,
                                      offer_candidates=True),
    )
    register(
        AgentSpec(
            name="code-planner-threat-replan",
            tier=6,
            summary=(
                "code-planner-tactics planning again on the decision a threat first "
                "appears, once per threat. In 200 exploration games 84% of deaths after "
                "a flagged threat had no plan made in between. Menus logged. "
                "code-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-threat-replan",
                                      race_check=True, log_menu=True, threat_replan=True),
    )
    register(
        AgentSpec(
            name="code-planner-threat-energizer",
            tier=6,
            summary=(
                "code-planner-threat-replan with a near energizer valued above escape "
                "under a threat: random energizers picked under threat in the "
                "exploration run returned +226 against the ranking's -237. "
                "code-planner-threat-replan is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-threat-energizer",
                                      race_check=True, log_menu=True, threat_replan=True,
                                      threat_energizer=True),
    )
    register(
        AgentSpec(
            name="code-planner-no-escape",
            tier=6,
            summary=(
                "code-planner-tactics with escape off the menu: a threat is left to the "
                "executor inside the plan in force. Escape begun at threat onset died "
                "within 300 frames 43% of the time, against 28% for keeping the calm "
                "plan. Menus logged. code-planner-tactics is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-no-escape",
                                      race_check=True, log_menu=True, offer_escape=False),
    )
    from .preturn import PreturnAgent
    register(
        AgentSpec(
            name="code-planner-preturn",
            tier=6,
            summary=(
                "code-planner-no-escape that holds the next corner's exit as soon as "
                "Pac-Man leaves the tile it decided on, so he cuts every corner fully. "
                "Recorded turns cut a mean 1.2 frames against ~4 available; ghosts "
                "cannot corner. code-planner-no-escape is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.EVERY_FRAME,
            strict_moves=False,
        ),
        lambda seed: PreturnAgent(
            CodePlannerAgent(seed=seed, name="code-planner-preturn", race_check=True,
                             log_menu=True, offer_escape=False),
            name="code-planner-preturn"),
    )
    from .pattern import PatternAgent, apple_routes, mid_fruit_routes

    def _pattern(name: str, mechanism: str, summary: str, routes=None) -> None:
        register(
            AgentSpec(name=name, tier=6, summary=summary, requires=llm_requires,
                      trigger=Trigger.EVERY_FRAME, strict_moves=False, mechanism=mechanism),
            lambda seed: PatternAgent(
                CodePlannerAgent(seed=seed, name=name, race_check=True, log_menu=True,
                                 offer_escape=False),
                name=name, routes=routes() if routes else None),
        )

    _pattern("code-pattern", "realtime", (
        "Replays a human's recorded level-1 route (358 tiles, from video, every dot "
        "covered) with each turn held as early as the corridor allows; ghosts are "
        "deterministic, so an exact replay clears level 1 again. Off the route, after a "
        "death or on level 2, code-planner-no-escape plays. That is the control."))
    _pattern("code-pattern-lockstep", "block", (
        "code-pattern with emulation paused for every reply: the functional check that "
        "the route replays at all, free of this harness's frame-or-two latency jitter."))
    _pattern("code-pattern-mid-fruit", "realtime", (
        "code-pattern plus the mid-fruit pattern on levels 2-4 (strawberry and both "
        "oranges): a human's recorded route for each level, from video, followed from the "
        "level's start until the game leaves it. code-pattern is the control."),
        routes=mid_fruit_routes)
    _pattern("code-pattern-mid-fruit-lockstep", "block", (
        "code-pattern-mid-fruit with emulation paused for every reply: the functional "
        "check that each level's route replays."), routes=mid_fruit_routes)
    _pattern("code-pattern-apple", "realtime", (
        "code-pattern-mid-fruit plus the apple pattern on every level from 5: a human's "
        "recorded route from video, followed from each level's start to tile 410 of 444, "
        "then code-planner-no-escape. code-pattern-mid-fruit is the control."),
        routes=apple_routes)
    _pattern("code-pattern-apple-lockstep", "block", (
        "code-pattern-apple with emulation paused for every reply: the functional check."),
        routes=apple_routes)

    from .lag import LagAgent

    def _lagged(base: str, lead: bool) -> None:
        """Lockstep twins of a pattern agent with human-speed timing, one per phase."""
        for phase in (0, 1):
            lag_name = f"{base}-lag{phase}"
            register(
                AgentSpec(name=lag_name, tier=6, requires=llm_requires,
                          trigger=Trigger.EVERY_FRAME, strict_moves=False, mechanism="block",
                          summary=(
                              f"{base} in lockstep with human-speed timing: asked on "
                              f"alternate frames (phase {phase}), its answer landing two "
                              "frames after the state it saw. Deterministic, so a human-speed "
                              "failure about that timing repeats and a fix can be tried in "
                              "one game.")),
                lambda seed, lag_name=lag_name, phase=phase: LagAgent(
                    PatternAgent(CodePlannerAgent(seed=seed, name=lag_name, race_check=True,
                                                  log_menu=True, offer_escape=False),
                                 name=lag_name, routes=apple_routes(), lead=lead),
                    name=lag_name, phase=phase),
            )

    _lagged("code-pattern-apple", lead=False)
    register(
        AgentSpec(name="code-pattern-timed", tier=6, requires=llm_requires,
                  trigger=Trigger.EVERY_FRAME, strict_moves=False,
                  summary=(
                      "code-pattern-apple timed for human speed: each next move is held "
                      "once Pac-Man will be on its tile when the input lands, two frames "
                      "after the state it answers, rather than once he is seen there - so "
                      "reversals and back-to-back turns land when they do in lockstep. "
                      "code-pattern-apple is the control.")),
        lambda seed: PatternAgent(
            CodePlannerAgent(seed=seed, name="code-pattern-timed", race_check=True,
                             log_menu=True, offer_escape=False),
            name="code-pattern-timed", routes=apple_routes(), lead=True),
    )
    _lagged("code-pattern-timed", lead=True)
    register(
        AgentSpec(
            name="code-planner-learned",
            tier=6,
            summary=(
                "code-planner-no-escape with half-quadrants and sweeps on the menu and a "
                "death model fitted on 13,615 logged plans: the ranking's pick stands "
                "unless another option is predicted at least 10 points less likely to end "
                "in death within 1,200 frames. Off-policy estimate +357 points a life "
                "[1,113, 1,891] against 1,108. code-planner-no-escape is the control."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed, name="code-planner-learned",
                                      race_check=True, log_menu=True, offer_escape=False,
                                      offer_candidates=True, death_model="default",
                                      safety_margin=0.10),
    )

    def _live(name: str, cls):
        """An agent playing on a self-measured prior snapshot (Design A)."""
        def factory(seed: int):
            from ..memory.priors import load_snapshot
            try:
                occupancy = load_snapshot(name)
            except FileNotFoundError as exc:
                raise AgentUnavailable(str(exc)) from exc
            return cls(seed=seed, name=name, occupancy=occupancy)
        return factory

    for base, cls, control in (("jev-planner", JevPlannerAgent, "jev-planner"),
                               ("code-planner", CodePlannerAgent, "code-planner")):
        register(
            AgentSpec(
                name=f"{base}-live",
                tier=6,
                summary=(
                    f"Design A: {base} with its two occupancy facts read from a "
                    f"prior snapshot measured under its own policy, instead of the "
                    f"frozen ghost-aware file. Everything else identical, so "
                    f"{control} on the same seeds is the control. Build the "
                    f"snapshot with `pacman-agent memory priors`."
                ),
                requires=llm_requires,
                trigger=Trigger.DECISION_POINT,
                strict_moves=False,
            ),
            _live(f"{base}-live", cls),
        )
    register(
        AgentSpec(
            name="jev-planner-lockstep",
            tier=6,
            summary=(
                "jev-planner with the game paused while Jev answers: each plan "
                "blocks, and the bridge freezes emulation until it lands, so a "
                "plan is adopted on the frame it was requested. The zero-latency "
                "end of the throttle test - what Jev's ~20 frames of plan lag cost."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
            mechanism="block",
        ),
        lambda seed: JevPlannerAgent(seed=seed, name="jev-planner-lockstep",
                                     blocking=True),
    )
    register(
        AgentSpec(
            name="haiku-planner",
            tier=6,
            summary=(
                "The two-loop planner with Haiku 4.5 choosing the goals instead of "
                "Jev. Over 100 games the code-only control beat jev-planner by "
                "+1,071 points, which cannot distinguish 'Jev chose badly' from "
                "'goal selection on this board is arithmetic'. This is the second "
                "data point: a text model in the Goal Loop, everything else shared."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: HaikuPlannerAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="code-planner",
            tier=6,
            summary=(
                "The control for jev-planner: identical goals, facts, triggers and "
                "routing, with the model replaced by a fixed rule. Separates "
                "'planning helps' from 'a model choosing plans helps', which a "
                "jev-planner score cannot do alone."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            strict_moves=False,
        ),
        lambda seed: CodePlannerAgent(seed=seed),
    )
    register(
        AgentSpec(
            name="llm-st",
            tier=6,
            summary=(
                "llm-stateless plus short-term memory: a MongoDB-backed LangGraph "
                "checkpointer, one thread per game."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            planned=True,
        )
    )
    register(
        AgentSpec(
            name="llm-st-lt",
            tier=7,
            summary=(
                "llm-st plus long-term memory: a MongoDB store read across games."
            ),
            requires=llm_requires,
            trigger=Trigger.DECISION_POINT,
            planned=True,
        )
    )


_register_builtins()
