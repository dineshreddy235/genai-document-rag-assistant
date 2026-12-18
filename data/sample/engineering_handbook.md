# Engineering Handbook (sample document)

## Code review
Every pull request requires at least one approving review before merging. Pull requests that change database schemas require two approving reviews, including one from a staff engineer.

## Deployment
Production deployments happen on Tuesdays and Thursdays between 10am and 2pm Eastern. Every deployment must have a documented rollback plan and passing automated tests in continuous integration.

## Incident response
Severity 1 incidents page the on-call engineer immediately and require a status update every 30 minutes. A written incident review is due within 3 business days after a severity 1 incident is resolved.

## Testing
New services must maintain at least 80 percent unit test coverage. Integration tests run against a staging environment that mirrors production data volumes.
