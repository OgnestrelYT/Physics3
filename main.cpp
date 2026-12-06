#include <SFML/Graphics.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>


constexpr int PHYSICS_HZ = 60;
constexpr int FAST_HZ = 240;
constexpr double SHOT_SPEED = 2000.0;
constexpr double SHOT_BOUNCE = 0.75;
constexpr double GRAVITY = 950.0;
constexpr double DT = 1.0 / PHYSICS_HZ;
constexpr int SUBSTEPS = FAST_HZ / PHYSICS_HZ;
constexpr int SOLVER_PASSES = 32;
constexpr int CCD_EVENT_LIMIT = 24;
constexpr double EPS = 1e-7;

static_assert(FAST_HZ >= PHYSICS_HZ && FAST_HZ % PHYSICS_HZ == 0, "FAST_HZ must be a multiple of PHYSICS_HZ");

struct Vec {
    double x = 0.0;
    double y = 0.0;
};

Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y}; }
Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y}; }
Vec operator*(Vec a, double k) { return {a.x * k, a.y * k}; }
double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y; }

struct Body {
    Vec p;
    Vec v;
    Vec half;
    double invMass;
    bool fast;
    double stamp = 0.0;
};

struct Pair {
    Body* a;
    Body* b;
};

struct Contact {
    Vec normal;
    double depth;
};

struct ShotHit {
    bool found = false;
    double time = 0.0;
    Vec position;
    double shotVx = 0.0;
    double otherVx = 0.0;
};

enum class Mode { Discrete, CCD, Multi };
enum class Scene { Wall, Stacks, Impact };

const char* modeName(Mode mode) {
    if (mode == Mode::Discrete) return "Discrete";
    if (mode == Mode::CCD) return "CCD";
    return "Multi-rate";
}

const char* sceneName(Scene scene) {
    if (scene == Scene::Wall) return "F1 Wall";
    if (scene == Scene::Stacks) return "F2 Stacks";
    return "F3 Impact";
}

Vec positionAt(const Body& b, double t) {
    return b.p + b.v * (t - b.stamp);
}

void moveTo(Body& b, double t) {
    b.p = positionAt(b, t);
    b.stamp = t;
}

bool overlap(const Body& a, const Body& b, double t, Contact& hit) {
    Vec d = positionAt(b, t) - positionAt(a, t);
    Vec half = a.half + b.half;
    double px = half.x - std::abs(d.x);
    double py = half.y - std::abs(d.y);
    if (px < -EPS || py < -EPS) return false;

    if (px <= py) {
        hit = {{d.x >= 0 ? 1.0 : -1.0, 0}, px};
    } else {
        hit = {{0, d.y >= 0 ? 1.0 : -1.0}, py};
    }
    return true;
}

bool axisInterval(double delta, double speed, double half,
                  double& enter, double& leave) {
    if (std::abs(speed) < EPS) {
        if (std::abs(delta) > half + EPS) return false;
        leave = std::numeric_limits<double>::infinity();
        enter = -leave;
        return true;
    }
    enter = (-half - delta) / speed;
    leave = (half - delta) / speed;
    if (enter > leave) std::swap(enter, leave);
    return true;
}

bool sweptAabb(const Body& a, const Body& b, double now, double remaining,
               double& time, Vec& normal) {
    Vec d = positionAt(b, now) - positionAt(a, now);
    Vec speed = b.v - a.v;
    Vec half = a.half + b.half;
    double xEnter, xLeave, yEnter, yLeave;
    if (!axisInterval(d.x, speed.x, half.x, xEnter, xLeave) ||
        !axisInterval(d.y, speed.y, half.y, yEnter, yLeave)) return false;

    double enter = std::max(xEnter, yEnter);
    double leave = std::min(xLeave, yLeave);
    if (enter < -EPS || enter > leave + EPS || enter > remaining + EPS) {
        return false;
    }

    if (xEnter >= yEnter) {
        normal = {speed.x < 0 ? 1.0 : -1.0, 0};
    } else {
        normal = {0, speed.y < 0 ? 1.0 : -1.0};
    }
    if (dot(speed, normal) >= -EPS) return false;

    time = std::clamp(enter, 0.0, remaining);
    return true;
}

class World {
public:
    void reset(Scene newScene, Mode newMode);
    void step();
    std::vector<double> snapshot() const;

    Scene scene = Scene::Wall;
    Mode mode = Mode::Discrete;
    std::vector<Body> fixed, normal, fast;
    ShotHit firstShotHit;
    int steps = 0;
    int fastSteps = 0;
    int shotContacts = 0;
    int cappedSteps = 0;

private:
    std::vector<Pair> pairs, fastPairs;

    bool resolve(Body& a, Body& b, Contact hit, double t);
    void solve(const std::vector<Pair>& list, double t);
    void stepCcd();
};

void World::reset(Scene newScene, Mode newMode) {
    scene = newScene;
    mode = newMode;
    steps = fastSteps = shotContacts = cappedSteps = 0;
    firstShotHit = {};
    pairs.clear();
    fastPairs.clear();
    fixed.clear();
    normal.clear();
    fast.clear();

    if (scene == Scene::Wall) {
        fixed.push_back({{320, 235}, {}, {5, 80}, 0.0, false});
        fast.push_back({{300, 235}, {SHOT_SPEED, 0}, {4, 4}, 4.0, true});
    } else {
        fixed.push_back({{450, 525}, {}, {450, 15}, 0.0, false});
        const int stackCounts[] = {5, 3, 2};
        const int impactCounts[] = {3, 4, 3};

        for (int column = 0; column < 3; ++column) {
            double x = 190.0 + 260.0 * column;
            fixed.push_back({{x, 476}, {}, {34, 34}, 0.0, false});

            int count = scene == Scene::Stacks ? stackCounts[column] : impactCounts[column];
            double gap = scene == Scene::Stacks ? 1.0 : 0.0;
            for (int level = 0; level < count; ++level) {
                double y = 425.0 - level * (34.0 + gap) - gap;
                normal.push_back({{x, y}, {}, {17, 17}, 1.0, false});
            }
        }
        if (scene == Scene::Impact) {
            fast.push_back({{416, 425}, {SHOT_SPEED, 0}, {4, 4}, 4.0, true});
        }
    }

    std::vector<Body*> bodies;
    for (Body& b : normal) bodies.push_back(&b);
    for (Body& b : fast) bodies.push_back(&b);
    for (Body& b : fixed) bodies.push_back(&b);

    for (std::size_t i = 0; i < bodies.size(); ++i) {
        for (std::size_t j = i + 1; j < bodies.size(); ++j) {
            Body* a = bodies[i];
            Body* b = bodies[j];
            if (a->invMass + b->invMass == 0.0) continue;
            pairs.push_back({a, b});
            if (a->fast || b->fast) fastPairs.push_back({a, b});
        }
    }
}

bool World::resolve(Body& a, Body& b, Contact hit, double t) {
    double vn = dot(b.v - a.v, hit.normal);
    if (vn >= -EPS && hit.depth <= EPS) return false;

    double invMass = a.invMass + b.invMass;
    moveTo(a, t);
    moveTo(b, t);

    if (hit.depth > EPS) {
        Vec correction = hit.normal * (hit.depth / invMass);
        a.p = a.p - correction * a.invMass;
        b.p = b.p + correction * b.invMass;
    }

    if (vn < -EPS) {
        bool shotPair = a.fast || b.fast;
        double restitution = shotPair && vn < -100.0 ? SHOT_BOUNCE : 0.0;
        double impulse = -(1.0 + restitution) * vn / invMass;
        a.v = a.v - hit.normal * (impulse * a.invMass);
        b.v = b.v + hit.normal * (impulse * b.invMass);

        if (shotPair && hit.normal.x != 0 && vn < -100.0) {
            const Body& shot = a.fast ? a : b;
            const Body& other = a.fast ? b : a;
            ++shotContacts;
            if (!firstShotHit.found) {
                firstShotHit = {true, steps * DT + t, shot.p, shot.v.x, other.v.x};
            }
        }
    }
    return true;
}

void World::solve(const std::vector<Pair>& list, double t) {
    for (int pass = 0; pass < SOLVER_PASSES; ++pass) {
        bool changed = false;
        for (const Pair& pair : list) {
            Contact hit;
            if (overlap(*pair.a, *pair.b, t, hit)) {
                if (resolve(*pair.a, *pair.b, hit, t)) changed = true;
            }
        }
        if (!changed) break;
    }
}

void World::stepCcd() {
    double now = 0.0;
    int events = 0;

    solve(pairs, now);

    while (DT - now > EPS && events < CCD_EVENT_LIMIT) {
        const Pair* nearest = nullptr;
        Vec nearestNormal;
        double earliest = DT - now;

        for (const Pair& pair : pairs) {
            double time;
            Vec n;
            if (sweptAabb(*pair.a, *pair.b, now, DT - now, time, n) &&
                (nearest == nullptr || time < earliest)) {
                nearest = &pair;
                earliest = time;
                nearestNormal = n;
            }
        }
        if (!nearest) break;

        now += earliest;
        resolve(*nearest->a, *nearest->b, {nearestNormal, 0.0}, now);
        solve(pairs, now);
        ++events;
    }

    if (events == CCD_EVENT_LIMIT && DT - now > EPS) ++cappedSteps;
    solve(pairs, DT);
}

void World::step() {
    for (Body& b : fixed) b.stamp = 0.0;
    for (Body& b : normal) {
        b.stamp = 0.0;
        b.v.y += GRAVITY * DT;
    }
    for (Body& b : fast) {
        b.stamp = 0.0;
    }

    if (mode == Mode::Discrete) {
        solve(pairs, DT);
    } else if (mode == Mode::CCD) {
        stepCcd();
    } else {
        for (int sub = 1; sub <= SUBSTEPS; ++sub) {
            double t = sub * DT / SUBSTEPS;
            for (Body& b : fast) moveTo(b, t);
            solve(sub == SUBSTEPS ? pairs : fastPairs, t);
            if (!fast.empty()) ++fastSteps;
        }
    }

    for (Body& b : normal) moveTo(b, DT);
    for (Body& b : fast) moveTo(b, DT);
    ++steps;
}

std::vector<double> World::snapshot() const {
    std::vector<double> state;
    for (const auto* group : {&normal, &fast}) {
        for (const Body& b : *group) {
            state.insert(state.end(), {b.p.x, b.p.y, b.v.x, b.v.y});
        }
    }
    state.insert(state.end(), {double(shotContacts), double(fastSteps), double(cappedSteps), firstShotHit.time, firstShotHit.shotVx, firstShotHit.otherVx});
    return state;
}

void benchmark() {
    using Clock = std::chrono::steady_clock;
    std::cout << "scene,mode,repeats,steps_per_run,physics_ms_per_frame,"
                 "fast_steps_per_frame,first_hit_ms,shot_vx_at_hit,other_vx_at_hit,"
                 "first_frame_shot_x,first_frame_shot_vx,wall_passed,wall_rebound,"
                 "stack_max_y_range_px,stack_max_speed_px_s,ccd_capped_steps,"
                 "repeatable\n";

    for (Scene scene : {Scene::Wall, Scene::Stacks, Scene::Impact}) {
        for (Mode mode : {Mode::Discrete, Mode::CCD, Mode::Multi}) {
            int repeats = scene == Scene::Wall ? 2000 : 5;
            int frames = scene == Scene::Wall ? 1 : scene == Scene::Stacks ? 6 * PHYSICS_HZ : PHYSICS_HZ;
            World world;
            double elapsedMs = 0.0;
            double totalFastSteps = 0.0;
            double firstX = 0.0, firstVx = 0.0;
            double range = 0.0, maxSpeed = 0.0;
            int caps = 0;
            bool repeatable = true;
            std::vector<std::vector<double>> reference;
            reference.reserve(frames);

            for (int run = 0; run < repeats; ++run) {
                world.reset(scene, mode);
                std::vector<double> minY(world.normal.size(), 1e9);
                std::vector<double> maxY(world.normal.size(), -1e9);

                for (int frame = 0; frame < frames; ++frame) {
                    auto start = Clock::now();
                    world.step();
                    auto end = Clock::now();
                    elapsedMs += std::chrono::duration<double, std::milli>(end - start).count();

                    if (frame == 0 && !world.fast.empty()) {
                        firstX = world.fast.front().p.x;
                        firstVx = world.fast.front().v.x;
                    }
                    if (scene == Scene::Stacks && frame + 1 >= 3 * PHYSICS_HZ) {
                        for (std::size_t i = 0; i < world.normal.size(); ++i) {
                            const Body& b = world.normal[i];
                            minY[i] = std::min(minY[i], b.p.y);
                            maxY[i] = std::max(maxY[i], b.p.y);
                            range = std::max(range, maxY[i] - minY[i]);
                            maxSpeed = std::max(maxSpeed, std::hypot(b.v.x, b.v.y));
                        }
                    }
                    if (run == 0) reference.push_back(world.snapshot());
                    else if (world.snapshot() != reference[frame]) repeatable = false;
                }
                caps += world.cappedSteps;
                totalFastSteps += world.fastSteps;
            }

            double totalFrames = double(repeats) * frames;
            std::cout << sceneName(scene) << ',' << modeName(mode) << ','
                      << repeats << ',' << frames << ',' << std::fixed
                      << std::setprecision(9) << elapsedMs / totalFrames << ','
                      << totalFastSteps / totalFrames << ',';
            if (world.firstShotHit.found) {
                std::cout << world.firstShotHit.time * 1000 << ','
                          << world.firstShotHit.shotVx << ',' << world.firstShotHit.otherVx;
            } else {
                std::cout << ",,";
            }
            std::cout << ',';
            if (scene != Scene::Stacks) std::cout << firstX << ',' << firstVx;
            else std::cout << ',';
            std::cout << ',';
            if (scene == Scene::Wall) {
                const Body& wall = world.fixed.front();
                double shotLeft = firstX - world.fast.front().half.x;
                bool passed = !world.firstShotHit.found && shotLeft > wall.p.x + wall.half.x;
                std::cout << passed << ',' << (world.firstShotHit.found && firstVx < 0.0);
            } else {
                std::cout << ',';
            }
            std::cout << ',';
            if (scene == Scene::Stacks) std::cout << range << ',' << maxSpeed;
            else std::cout << ',';
            std::cout << ',' << caps << ',' << (repeatable ? "yes" : "no") << '\n';
        }
    }
}

void drawBody(sf::RenderWindow& window, Vec p, Vec half, sf::Color color, sf::Color outline, float lineWidth) {
    sf::RectangleShape shape({float(2 * half.x), float(2 * half.y)});
    shape.setPosition({float(p.x - half.x), float(p.y - half.y)});
    shape.setFillColor(color);
    shape.setOutlineColor(outline);
    shape.setOutlineThickness(-lineWidth);
    window.draw(shape);
}

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        benchmark();
        return 0;
    }

    sf::RenderWindow window(sf::VideoMode({1000, 610}), "PR3 Mechanics",
                            sf::Style::Titlebar | sf::Style::Close);
    window.setFramerateLimit(60);
    window.setKeyRepeatEnabled(false);
    sf::View wallView({320.f, 235.f}, {100.f, 61.f});
    sf::View arenaView({450.f, 275.f}, {900.f, 549.f});

    World world;
    world.reset(Scene::Wall, Mode::Discrete);
    bool paused = true;
    bool showContact = true;
    double accumulator = 0.0;
    sf::Clock clock;

    while (window.isOpen()) {
        double frameTime = std::min(0.1, double(clock.restart().asSeconds()));
        bool singleStep = false;
        bool reset = false;
        Scene scene = world.scene;
        Mode mode = world.mode;

        while (auto event = window.pollEvent()) {
            if (event->is<sf::Event::Closed>()) window.close();
            const auto* pressed = event->getIf<sf::Event::KeyPressed>();
            if (!pressed) continue;
            using Key = sf::Keyboard::Key;
            switch (pressed->code) {
                case Key::Escape: window.close(); break;
                case Key::Num1: mode = Mode::Discrete; reset = true; break;
                case Key::Num2: mode = Mode::CCD; reset = true; break;
                case Key::Num3: mode = Mode::Multi; reset = true; break;
                case Key::F1: scene = Scene::Wall; reset = true; break;
                case Key::F2: scene = Scene::Stacks; reset = true; break;
                case Key::F3: scene = Scene::Impact; reset = true; break;
                case Key::R: reset = true; break;
                case Key::Space: paused = !paused; accumulator = 0.0; break;
                case Key::Right: singleStep = paused; break;
                case Key::C: showContact = !showContact; break;
                default: break;
            }
        }

        if (!window.isOpen()) break;
        if (reset) {
            world.reset(scene, mode);
            paused = true;
            accumulator = 0.0;
        }

        int lastSteps = 0;
        int lastFastSteps = world.fastSteps;
        double stepTimeMs = 0.0;
        auto physicsStart = std::chrono::steady_clock::now();
        if (singleStep) {
            world.step();
            ++lastSteps;
        } else if (!paused) {
            accumulator += frameTime;
            while (accumulator >= DT) {
                world.step();
                accumulator -= DT;
                ++lastSteps;
            }
        }
        if (lastSteps != 0) {
            auto end = std::chrono::steady_clock::now();
            stepTimeMs = std::chrono::duration<double, std::milli>(
                end - physicsStart).count();
        }

        std::ostringstream title;
        title << sceneName(world.scene) << " | " << modeName(world.mode) << " | " << (paused ? "Paused" : "Running") << " | step " << world.steps;
        if (!world.fast.empty()) {
            title << std::fixed << std::setprecision(2) << " | x=" << world.fast.front().p.x << " vx=" << world.fast.front().v.x;
        }
        if (world.firstShotHit.found) {
            title << " | hit " << world.firstShotHit.time * 1000.0 << " ms";
            if (world.scene == Scene::Impact) title << " block vx=" << world.firstShotHit.otherVx;
        }
        if (lastSteps > 0) {
            title << " | fast: " << world.fastSteps - lastFastSteps << " | physics " << std::setprecision(3) << std::fixed << stepTimeMs << " ms";
        }
        window.setTitle(title.str());

        bool wall = world.scene == Scene::Wall;
        window.setView(wall ? wallView : arenaView);
        window.clear(sf::Color(25, 29, 38));

        for (const Body& b : world.fixed) {
            drawBody(window, b.p, b.half, sf::Color(111, 122, 145),
                     sf::Color(159, 170, 190), wall ? 0.15f : 1.0f);
        }
        for (const Body& b : world.normal) {
            drawBody(window, b.p, b.half, sf::Color(88, 161, 190),
                     sf::Color(142, 207, 221), 1.4f);
        }
        if (wall && world.steps > 0) {
            drawBody(window, {300, 235}, {4, 4}, sf::Color::Transparent,
                     sf::Color(132, 145, 170), 0.17f);
        }
        if (showContact && world.firstShotHit.found) {
            drawBody(window, world.firstShotHit.position, {4, 4}, sf::Color::Transparent,
                     sf::Color(255, 208, 100), wall ? 0.23f : 1.0f);
        }
        for (const Body& b : world.fast) {
            drawBody(window, b.p, b.half, sf::Color(245, 137, 84),
                     sf::Color(255, 205, 135), wall ? 0.18f : 1.0f);
        }
        window.display();
    }
}